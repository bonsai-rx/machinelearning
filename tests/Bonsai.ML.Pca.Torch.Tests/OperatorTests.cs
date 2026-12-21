using System.Linq.Expressions;
using System.Reactive.Linq;
using System.Text;
using System.Xml;
using System.Xml.Serialization;
using Bonsai.Dag;
using Bonsai.Expressions;
using Bonsai.ML.Torch.Random;
using Bonsai.Reactive;
using static TorchSharp.torch;

namespace Bonsai.ML.Pca.Torch.Tests;

using GraphNode = Node<ExpressionBuilder, ExpressionBuilderArgument>;

/// <summary>
/// A source of a single tensor for workflows assembled in tests.
/// </summary>
[Combinator]
[WorkflowElementCategory(ElementCategory.Source)]
public class TensorSource
{
    /// <summary>
    /// Gets or sets the tensor emitted by the source.
    /// </summary>
    [XmlIgnore]
    public Tensor? Value { get; set; }

    /// <summary>
    /// Emits the tensor once.
    /// </summary>
    public IObservable<Tensor> Process()
    {
        return Observable.Return(Value!);
    }
}

/// <summary>
/// Tests for the operators of the package, built and run as workflows.
/// </summary>
[TestClass]
public class OperatorTests
{
    // Adds an element to the workflow and connects the specified nodes to it, in order
    private static GraphNode Add(ExpressionBuilderGraph workflow, object element, params GraphNode[] inputs)
    {
        var builder = element as ExpressionBuilder ?? new CombinatorBuilder { Combinator = element };
        var node = workflow.Add(builder);
        for (int i = 0; i < inputs.Length; i++)
        {
            workflow.AddEdge(inputs[i], node, new ExpressionBuilderArgument(i));
        }

        return node;
    }

    // A workflow whose output is the model created by the specified operator
    private static IObservable<T> BuildCreatePca<T>(CreatePca createPca) where T : PcaBaseModel
    {
        var workflow = new ExpressionBuilderGraph();
        Add(workflow, new WorkflowOutputBuilder(), Add(workflow, createPca));
        return workflow.BuildObservable<T>();
    }

    [TestMethod]
    [DataRow(PcaModelType.Pca, typeof(Pca))]
    [DataRow(PcaModelType.ProbabilisticPca, typeof(ProbabilisticPca))]
    [DataRow(PcaModelType.OnlinePcaGha, typeof(OnlinePcaGha))]
    [DataRow(PcaModelType.OnlineProbabilisticPca, typeof(OnlineProbabilisticPca))]
    public void TestOutputTypeFollowsModelType(PcaModelType modelType, Type expected)
    {
        var createPca = new CreatePca { ModelType = modelType };
        var expression = createPca.Build(Enumerable.Empty<Expression>());
        Assert.AreEqual(typeof(IObservable<>).MakeGenericType(expected), expression.Type);
    }

    [TestMethod]
    public void TestEachSubscriptionReceivesItsOwnUnfittedModel()
    {
        var createPca = new CreatePca { Model = new OnlinePcaGha { NumComponents = 3, LearningRate = 0.5 } };
        var source = BuildCreatePca<OnlinePcaGha>(createPca);

        OnlinePcaGha? first = null;
        OnlinePcaGha? second = null;
        using var firstSubscription = source.Subscribe(model => first = model);
        using var secondSubscription = source.Subscribe(model => second = model);

        Assert.IsNotNull(first);
        Assert.IsNotNull(second);
        Assert.AreNotSame(first, second);
        Assert.AreNotSame(createPca.Model, first);
        Assert.AreNotSame(createPca.Model, second);
        Assert.AreEqual(3, second.NumComponents);
        Assert.AreEqual(0.5, second.LearningRate);

        first.Fit(randn(50, 4));
        Assert.AreEqual(4, first.NumFeatures);
        Assert.IsNull(second.NumFeatures);
        Assert.IsNull(createPca.Model.NumFeatures);

        firstSubscription.Dispose();
        Assert.IsTrue(first.Components.IsInvalid);

        second.Fit(randn(50, 5));
        Assert.AreEqual(5, second.NumFeatures);
    }

    [TestMethod]
    public void TestNewSubscriptionUsesCurrentConfiguration()
    {
        var createPca = new CreatePca { Model = new Pca { NumComponents = 3 } };
        var source = BuildCreatePca<Pca>(createPca);

        Pca? first = null;
        using (source.Subscribe(model => first = model))
        {
            first!.Fit(randn(50, 4));
            createPca.Model.NumComponents = 4;
            Assert.AreEqual(3, first.NumComponents);
        }

        Pca? second = null;
        using (source.Subscribe(model => second = model))
        {
            Assert.AreNotSame(first, second);
            Assert.AreEqual(4, second!.NumComponents);
            Assert.IsNull(second.NumFeatures);
        }
    }

    [TestMethod]
    public void TestMappedGeneratorIsCopiedToCreatedModel()
    {
        var workflow = new ExpressionBuilderGraph();
        var mapping = new PropertyMappingBuilder();
        mapping.PropertyMappings.Add(new PropertyMapping { Name = nameof(OnlinePcaGha.Generator) });
        var generator = Add(workflow, mapping, Add(workflow, new CreateGenerator { Seed = 1 }));
        var createPca = new CreatePca { ModelType = PcaModelType.OnlinePcaGha };
        Add(workflow, new WorkflowOutputBuilder(), Add(workflow, createPca, generator));

        OnlinePcaGha? model = null;
        using var subscription = workflow.BuildObservable<OnlinePcaGha>().Subscribe(value => model = value);

        Assert.IsNotNull(model);
        Assert.IsNotNull(model.Generator);
        Assert.AreSame(((OnlinePcaGha)createPca.Model).Generator, model.Generator);
    }

    [TestMethod]
    public void TestSerializationPreservesModelConfiguration()
    {
        foreach (var modelType in Enum.GetValues<PcaModelType>())
        {
            var createPca = new CreatePca { ModelType = modelType };
            ModelConfiguration.SetNonDefaultValues(createPca.Model);
            var workflowBuilder = new WorkflowBuilder();
            workflowBuilder.Workflow.Add(createPca);

            var xml = new StringBuilder();
            using (var writer = XmlWriter.Create(xml, new XmlWriterSettings { Indent = true }))
            {
                WorkflowBuilder.Serializer.Serialize(writer, workflowBuilder);
            }

            using var reader = XmlReader.Create(new StringReader(xml.ToString()));
            var deserialized = (WorkflowBuilder)WorkflowBuilder.Serializer.Deserialize(reader)!;
            var result = (CreatePca)deserialized.Workflow.Single().Value;

            Assert.AreEqual(modelType, result.ModelType);
            var serialized = ModelConfiguration.GetProperties(createPca.Model)
                .Where(property => !property.IsDefined(typeof(XmlIgnoreAttribute), inherit: true));
            foreach (var property in serialized)
            {
                Assert.AreEqual(property.GetValue(createPca.Model), property.GetValue(result.Model), $"{modelType}.{property.Name}");
            }
        }
    }

    [TestMethod]
    [DataRow(PcaModelType.Pca)]
    [DataRow(PcaModelType.ProbabilisticPca)]
    [DataRow(PcaModelType.OnlinePcaGha)]
    [DataRow(PcaModelType.OnlineProbabilisticPca)]
    public void TestFitThenTransform(PcaModelType modelType)
    {
        manual_seed(0);
        var workflow = new ExpressionBuilderGraph();
        var model = Add(workflow, new CreatePca { ModelType = modelType });
        var data = Add(workflow, new TensorSource { Value = randn(200, 4) });
        var fitted = Add(workflow, new Fit(), Add(workflow, new CombineLatest(), model, data));
        Add(workflow, new WorkflowOutputBuilder(), Add(workflow, new Transform(), fitted));

        var transformed = workflow.BuildObservable<Tensor>().Take(1).Wait();
        CollectionAssert.AreEqual(new long[] { 200, 2 }, transformed.shape);
    }

    [TestMethod]
    [DataRow(PcaModelType.Pca)]
    [DataRow(PcaModelType.ProbabilisticPca)]
    [DataRow(PcaModelType.OnlinePcaGha)]
    [DataRow(PcaModelType.OnlineProbabilisticPca)]
    public void TestFitAndTransformThenReconstruct(PcaModelType modelType)
    {
        manual_seed(0);
        var workflow = new ExpressionBuilderGraph();
        var data = Add(workflow, new TensorSource { Value = randn(200, 4) });
        var model = Add(workflow, new CreatePca { ModelType = modelType });
        var transformed = Add(workflow, new FitAndTransform(), Add(workflow, new CombineLatest(), data, model));
        Add(workflow, new WorkflowOutputBuilder(), Add(workflow, new Reconstruct(), transformed));

        var reconstructed = workflow.BuildObservable<Tensor>().Take(1).Wait();
        CollectionAssert.AreEqual(new long[] { 200, 4 }, reconstructed.shape);
    }

    [TestMethod]
    public void TestWorkflowMatchesModel()
    {
        manual_seed(0);
        var data = randn(200, 4);
        var workflow = new ExpressionBuilderGraph();
        var model = Add(workflow, new CreatePca { Model = new Pca { NumComponents = 3 } });
        var source = Add(workflow, new TensorSource { Value = data });
        var transformed = Add(workflow, new FitAndTransform(), Add(workflow, new CombineLatest(), model, source));
        Add(workflow, new WorkflowOutputBuilder(), Add(workflow, new MemberSelectorBuilder { Selector = "Item2" }, transformed));

        var result = workflow.BuildObservable<Tensor>().Take(1).Wait();
        using var expected = new Pca { NumComponents = 3 };
        Assert.IsTrue(allclose(expected.FitAndTransform(data), result));
    }
}
