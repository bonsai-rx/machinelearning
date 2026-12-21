using System.Linq.Expressions;
using System.Text;
using System.Xml;
using System.Xml.Serialization;
using Bonsai.Expressions;
using static TorchSharp.torch;

namespace Bonsai.ML.Pca.Torch.Tests;

/// <summary>
/// Tests for the models created by the <see cref="CreatePca"/> operator.
/// </summary>
[TestClass]
public class CreatePcaTests
{
    // The output sequence of the specified operator
    private static IObservable<T> Build<T>(CreatePca createPca) where T : PcaBaseModel
    {
        var expression = createPca.Build(Enumerable.Empty<Expression>());
        return Expression.Lambda<Func<IObservable<T>>>(expression).Compile()();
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
        var source = Build<OnlinePcaGha>(createPca);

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
        var source = Build<Pca>(createPca);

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
}
