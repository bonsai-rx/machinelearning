using Bonsai.Dag;
using Bonsai.Expressions;
using Bonsai.ML.Tests.Utilities;
using Bonsai.ML.Torch.NeuralNets;
using Bonsai.Reactive;
using System.Reactive.Linq;
using TorchSharp;
using static TorchSharp.torch;
using Linear = Bonsai.ML.Torch.NeuralNets.Linear.Linear;
using Loss = Bonsai.ML.Torch.NeuralNets.Loss;
using Optimizer = Bonsai.ML.Torch.NeuralNets.Optimizer;

namespace Bonsai.ML.Torch.Tests;

using GraphNode = Node<ExpressionBuilder, ExpressionBuilderArgument>;

/// <summary>
/// Keeps a reference to every tensor of a sequence.
/// </summary>
[Combinator]
public class CaptureTensors
{
    public List<Tensor> Tensors { get; } = [];

    public IObservable<Tensor> Process(IObservable<Tensor> source)
    {
        return source.Do(Tensors.Add);
    }
}

/// <summary>
/// Creates an array with two copies of each tensor.
/// </summary>
[Combinator]
public class CloneToArray
{
    public IObservable<Tensor[]> Process(IObservable<Tensor> source)
    {
        return source.Select(tensor => new[] { tensor.clone(), tensor.clone() });
    }
}

/// <summary>
/// Fails on the element with the specified index.
/// </summary>
[Combinator]
public class FailAt
{
    public int Index { get; set; }

    public IObservable<Tensor> Process(IObservable<Tensor> source)
    {
        return source.Select((tensor, index) => index == Index ? throw new InvalidOperationException("The element failed.") : tensor);
    }
}

[TestClass]
public class DisposeScopeTests
{
    // A sequence of tensors of ones, one for each step
    static GraphNode AddTensors(ExpressionBuilderGraph workflow, int count, params long[] size)
    {
        var range = workflow.Add(new Bonsai.Reactive.Range { Start = 0, Count = count });
        return workflow.Add(new Ones { Size = size }, range);
    }

    // A dispose scope around the nodes which the specified function adds after the input
    static NewDisposeScope CreateScope(Func<ExpressionBuilderGraph, GraphNode, GraphNode> body)
    {
        var scope = new NewDisposeScope();
        var input = scope.Workflow.Add(new WorkflowInputBuilder());
        scope.Workflow.Output(body(scope.Workflow, input));
        return scope;
    }

    static void AssertValid(IEnumerable<Tensor> tensors, int count)
    {
        var list = tensors.ToList();
        Assert.AreEqual(count, list.Count);
        Assert.IsTrue(list.All(tensor => !tensor.IsInvalid), "A tensor which should be valid was disposed.");
    }

    static void AssertDisposed(IEnumerable<Tensor> tensors, int count)
    {
        var list = tensors.ToList();
        Assert.AreEqual(count, list.Count);
        Assert.IsTrue(list.All(tensor => tensor.IsInvalid), "A tensor which should be disposed is valid.");
    }

    [TestMethod]
    public void NewDisposeScope_EachElement_DisposesIntermediateTensorsOnly()
    {
        var inputs = new CaptureTensors();
        var intermediates = new CaptureTensors();
        var workflow = new ExpressionBuilderGraph();
        var source = workflow.Add(inputs, AddTensors(workflow, 3, 2));
        var scope = CreateScope((graph, input) =>
            graph.Add(new Clone(), graph.Add(intermediates, graph.Add(new Clone(), input))));
        workflow.Output(workflow.Add(scope, source));

        var outputs = workflow.Run<Tensor>();
        AssertValid(outputs, 3);
        AssertValid(inputs.Tensors, 3);
        AssertDisposed(intermediates.Tensors, 3);
        Assert.AreEqual(2, outputs[0].sum().ToSingle());
    }

    [TestMethod]
    public void NewDisposeScope_AfterRoundTrip_EmitsValidOutputs()
    {
        var workflow = new ExpressionBuilderGraph();
        var scope = CreateScope((graph, input) => graph.Add(new Clone(), graph.Add(new Clone(), input)));
        workflow.Output(workflow.Add(scope, AddTensors(workflow, 3, 2)));
        AssertValid(workflow.RoundTrip().Run<Tensor>(), 3);
    }

    [TestMethod]
    public void NewDisposeScope_TensorsCreatedDownstream_AreNotInScope()
    {
        var downstream = new CaptureTensors();
        var workflow = new ExpressionBuilderGraph();
        var scope = CreateScope((graph, input) => graph.Add(new Clone(), input));
        var cloned = workflow.Add(new Clone(), workflow.Add(scope, AddTensors(workflow, 3, 2)));
        workflow.Output(workflow.Add(downstream, cloned));

        AssertValid(workflow.Run<Tensor>(), 3);
        AssertValid(downstream.Tensors, 3);
    }

    [TestMethod]
    public void NewDisposeScope_TupleOutput_KeepsEveryItem()
    {
        var workflow = new ExpressionBuilderGraph();
        var scope = CreateScope((graph, input) =>
            graph.Add(new Zip(), graph.Add(new Clone(), input), graph.Add(new Clone(), input)));
        workflow.Output(workflow.Add(scope, AddTensors(workflow, 3, 2)));

        var outputs = workflow.Run<Tuple<Tensor, Tensor>>();
        AssertValid(outputs.Select(output => output.Item1), 3);
        AssertValid(outputs.Select(output => output.Item2), 3);
    }

    [TestMethod]
    public void NewDisposeScope_ArrayOutput_KeepsEveryTensor()
    {
        var workflow = new ExpressionBuilderGraph();
        var scope = CreateScope((graph, input) => graph.Add(new CloneToArray(), input));
        workflow.Output(workflow.Add(scope, AddTensors(workflow, 3, 2)));
        AssertValid(workflow.Run<Tensor[]>().SelectMany(output => output), 6);
    }

    [TestMethod]
    public void NewDisposeScope_TwoInputs_OpensScopeForEachNotification()
    {
        var scope = new NewDisposeScope();
        var first = scope.Workflow.Add(new WorkflowInputBuilder { Index = 0 });
        var second = scope.Workflow.Add(new WorkflowInputBuilder { Index = 1 });
        scope.Workflow.Output(scope.Workflow.Add(new AddBuilder(), scope.Workflow.Add(new Zip(), first, second)));

        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(scope, AddTensors(workflow, 3, 2), AddTensors(workflow, 3, 2)));
        var outputs = workflow.Run<Tensor>();
        AssertValid(outputs, 3);
        Assert.AreEqual(4, outputs[2].sum().ToSingle());
    }

    [TestMethod]
    public void NewDisposeScope_AsynchronousOutput_IsEmitted()
    {
        var workflow = new ExpressionBuilderGraph();
        var scope = CreateScope((graph, input) =>
            graph.Add(new Clone(), graph.Add(new Delay { DueTime = TimeSpan.FromMilliseconds(20) }, input)));
        workflow.Output(workflow.Add(scope, AddTensors(workflow, 3, 2)));
        AssertValid(workflow.Run<Tensor>(), 3);
    }

    [TestMethod]
    public void NewDisposeScope_ErrorInsideScope_ClosesScope()
    {
        var workflow = new ExpressionBuilderGraph();
        var scope = CreateScope((graph, input) => graph.Add(new FailAt { Index = 1 }, graph.Add(new Clone(), input)));
        workflow.Output(workflow.Add(scope, AddTensors(workflow, 3, 2)));

        var exception = Assert.ThrowsException<InvalidOperationException>(() => workflow.Run<Tensor>());
        Assert.AreEqual("The element failed.", exception.Message);

        // A scope left open on the thread would dispose this tensor when a later scope is closed
        var tensor = ones(2);
        NewDisposeScope_EachElement_DisposesIntermediateTensorsOnly();
        Assert.IsFalse(tensor.IsInvalid);
    }

    [TestMethod]
    public void NewDisposeScope_WithoutWorkflowInput_FailsToBuild()
    {
        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(new NewDisposeScope(), AddTensors(workflow, 1, 2)));
        var exception = Assert.ThrowsException<WorkflowBuildException>(() => workflow.Build());
        StringAssert.Contains(exception.Message, "at least one WorkflowInput");
    }

    // The inner scope moves one tensor to the outer scope and detaches another
    static (NewDisposeScope outer, CaptureTensors moved, CaptureTensors detached, CaptureTensors innerOutputs) CreateNestedScopes()
    {
        var moved = new CaptureTensors();
        var detached = new CaptureTensors();
        var innerOutputs = new CaptureTensors();
        var inner = CreateScope((graph, input) =>
        {
            graph.Add(moved, graph.Add(new MoveToOuterDisposeScope(), graph.Add(new Clone(), input)));
            graph.Add(detached, graph.Add(new DetachFromDisposeScope(), graph.Add(new Clone(), input)));
            return graph.Add(new Clone(), input);
        });
        var outer = CreateScope((graph, input) =>
            graph.Add(new Clone(), graph.Add(innerOutputs, graph.Add(inner, input))));
        return (outer, moved, detached, innerOutputs);
    }

    [TestMethod]
    public void MoveToOuterDisposeScope_NestedScope_IsDisposedWithOuterScope()
    {
        var (outer, moved, detached, innerOutputs) = CreateNestedScopes();
        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(outer, AddTensors(workflow, 3, 2)));

        AssertValid(workflow.Run<Tensor>(), 3);
        AssertDisposed(moved.Tensors, 3);
        AssertDisposed(innerOutputs.Tensors, 3);
        AssertValid(detached.Tensors, 3);
    }

    [TestMethod]
    public void MoveToOuterDisposeScope_OutermostScope_KeepsTensor()
    {
        var moved = new CaptureTensors();
        var workflow = new ExpressionBuilderGraph();
        var scope = CreateScope((graph, input) =>
        {
            graph.Add(moved, graph.Add(new MoveToOuterDisposeScope(), graph.Add(new Clone(), input)));
            return graph.Add(new Clone(), input);
        });
        workflow.Output(workflow.Add(scope, AddTensors(workflow, 3, 2)));

        AssertValid(workflow.Run<Tensor>(), 3);
        AssertValid(moved.Tensors, 3);
    }

    // Every element is added to a copy of the first element, which is created in the scope of that element
    static NewDisposeScope CreateScopeHoldingTensor(bool detach)
    {
        return CreateScope((graph, input) =>
        {
            var held = graph.Add(new Clone(), graph.Add(new Take { Count = 1 }, input));
            if (detach)
                held = graph.Add(new DetachFromDisposeScope(), held);

            var skipped = graph.Add(new Skip { Count = 1 }, input);
            return graph.Add(new AddBuilder(), graph.Add(new WithLatestFrom(), skipped, held));
        });
    }

    [TestMethod]
    public void DetachFromDisposeScope_TensorHeldBetweenElements_StaysValid()
    {
        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(CreateScopeHoldingTensor(detach: true), AddTensors(workflow, 4, 2)));
        var outputs = workflow.Run<Tensor>();
        AssertValid(outputs, 3);
        Assert.AreEqual(4, outputs[2].sum().ToSingle());
    }

    [TestMethod]
    public void NewDisposeScope_TensorHeldBetweenElements_IsDisposed()
    {
        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(CreateScopeHoldingTensor(detach: false), AddTensors(workflow, 4, 2)));
        Assert.ThrowsException<InvalidOperationException>(() => workflow.Run<Tensor>());
    }

    [TestMethod]
    public void MoveToOuterDisposeScope_ElementWithoutTensors_Throws()
    {
        var workflow = new ExpressionBuilderGraph();
        var range = workflow.Add(new Bonsai.Reactive.Range { Start = 0, Count = 1 });
        workflow.Output(workflow.Add(new MoveToOuterDisposeScope(), range));
        var exception = Assert.ThrowsException<InvalidOperationException>(() => workflow.Run<int>());
        StringAssert.Contains(exception.Message, "requires a tensor");
    }

    // One training step of the model and the optimizer shared under their names
    static GraphNode AddTrainingStep(ExpressionBuilderGraph workflow, GraphNode batch)
    {
        var zero = workflow.Add(new ZeroGradient { Name = "Optimizer" }, batch);
        var item1 = workflow.Add(new MemberSelectorBuilder { Selector = "Item1" }, zero);
        var item2 = workflow.Add(new MemberSelectorBuilder { Selector = "Item2" }, zero);
        var prediction = workflow.Add(new ForwardBuilder { Name = "Model" }, item1);
        var loss = workflow.Add(new LossBuilder { LossModule = new Loss.MeanSquaredError() }, workflow.Add(new Zip(), prediction, item2));
        return workflow.Add(new OptimizationStep { Name = "Optimizer" }, workflow.Add(new Backward(), loss));
    }

    // Trains the model inside a dispose scope and returns the loss of each step with the model
    static IList<Tuple<Tensor, TModule>> Train<TModule>(object model, int steps)
    {
        var workflow = new ExpressionBuilderGraph();
        var module = workflow.Subject("Model", workflow.Add(model));
        workflow.Subject("Optimizer", workflow.Add(new OptimizerBuilder { OptimizerModule = new Optimizer.StochasticGradientDescent { LearningRate = 0.2 } }, module));

        var x = workflow.Add(new Reshape { Dimensions = [32, 1] }, workflow.Add(new LinSpace { Start = -1, End = 1, Count = 32 }));
        workflow.Subject("Data", workflow.Add(new LinearTarget(), x));
        var range = workflow.Add(new Bonsai.Reactive.Range { Start = 0, Count = steps });
        var latest = workflow.Add(new WithLatestFrom(), range, workflow.Add(new SubscribeSubject { Name = "Data" }));
        var batch = workflow.Add(new MemberSelectorBuilder { Selector = "Item2" }, latest);

        var scope = CreateScope(AddTrainingStep);
        var step = workflow.Add(scope, batch);
        workflow.Output(workflow.Add(new WithLatestFrom(), step, workflow.Add(new SubscribeSubject { Name = "Model" })));
        return workflow.RoundTrip().Run<Tuple<Tensor, TModule>>();
    }

    [TestMethod]
    public void NewDisposeScope_TrainingStep_ConvergesAndKeepsParameters()
    {
        const int Steps = 300;
        var model = new LinearModuleBuilder { LinearModule = new Linear { InputSize = 1, OutputSize = 1 } };
        var before = Tensor.TotalCount;
        var results = Train<TorchSharp.Modules.Linear>(model, Steps);
        var created = Tensor.TotalCount - before;

        var loss = results.Last().Item1.ToDouble();
        Assert.IsTrue(loss < 1e-3, $"The loss was {loss}.");
        AssertValid(results.Select(result => result.Item1), Steps);

        var module = results.Last().Item2;
        Assert.AreEqual(2, module.weight.ToDouble(), 0.05);
        Assert.AreEqual(1, module.bias.ToDouble(), 0.05);
        Assert.AreEqual(3, module.call(ones(1, 1)).ToDouble(), 0.1);

        // Only the loss of each step outlives the step
        Assert.IsTrue(created < 2 * Steps, $"{created} tensors were left after {Steps} steps.");
    }

    [TestMethod]
    public void NewDisposeScope_TrainingStepOfWorkflowModule_ConvergesAndKeepsParameters()
    {
        // The model is the function scale * x + offset, where both terms are parameters
        var model = new CreateModule { Name = "Affine" };
        var graph = model.Workflow;
        var scale = graph.Add(new RegisterParameter { Name = "scale" }, graph.Add(new Zeros { Size = [1] }));
        var offset = graph.Add(new RegisterParameter { Name = "offset" }, graph.Add(new Zeros { Size = [1] }));
        var input = graph.Add(new WorkflowInputBuilder());
        var scaled = graph.Add(new MultiplyBuilder(), graph.Add(new WithLatestFrom(), input, scale));
        graph.Output(graph.Add(new AddBuilder(), graph.Add(new WithLatestFrom(), scaled, offset)));

        var results = Train<WorkflowModule<Tensor, Tensor>>(model, steps: 300);
        var loss = results.Last().Item1.ToDouble();
        Assert.IsTrue(loss < 1e-3, $"The loss was {loss}.");

        var module = results.Last().Item2;
        Assert.AreEqual(2, module.get_parameter("scale").ToDouble(), 0.05);
        Assert.AreEqual(1, module.get_parameter("offset").ToDouble(), 0.05);
        Assert.AreEqual(3, module.call(ones(1)).ToDouble(), 0.1);
    }

    // A module which multiplies its input by a parameter, adds a buffer and adds a tensor it creates itself
    static CreateModule CreateModuleWithState()
    {
        var module = new CreateModule { Name = "StateModule" };
        var graph = module.Workflow;
        var scale = graph.Add(new RegisterParameter { Name = "scale" }, graph.Add(new Ones { Size = [1] }));
        var offset = graph.Add(new RegisterBuffer { Name = "offset" }, graph.Add(new Ones { Size = [1] }));
        var constant = graph.Add(new Ones { Size = [1] });
        var input = graph.Add(new WorkflowInputBuilder());
        var scaled = graph.Add(new MultiplyBuilder(), graph.Add(new WithLatestFrom(), input, scale));
        var shifted = graph.Add(new AddBuilder(), graph.Add(new WithLatestFrom(), scaled, offset));
        graph.Output(graph.Add(new AddBuilder(), graph.Add(new WithLatestFrom(), shifted, constant)));
        return module;
    }

    [TestMethod]
    public void CreateModule_CreatedInsideDisposeScope_KeepsItsTensors()
    {
        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(CreateModuleWithState()));

        WorkflowModule<Tensor, Tensor> module;
        using (torch.NewDisposeScope())
        {
            module = workflow.Run<WorkflowModule<Tensor, Tensor>>().Single();
        }

        Assert.IsFalse(module.get_parameter("scale").IsInvalid);
        Assert.IsFalse(module.get_buffer("offset").IsInvalid);
        Assert.AreEqual(3, module.call(ones(1)).ToSingle());
    }

    [TestMethod]
    public void CreateModule_MovedInsideDisposeScope_KeepsItsTensors()
    {
        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(CreateModuleWithState()));
        var module = workflow.Run<WorkflowModule<Tensor, Tensor>>().Single();
        using (torch.NewDisposeScope())
        {
            module.to(ScalarType.Float64);
        }

        Assert.AreEqual(3, module.call(ones(1, dtype: ScalarType.Float64)).ToDouble());
    }
}
