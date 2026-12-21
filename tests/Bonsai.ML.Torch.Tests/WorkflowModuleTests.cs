using Bonsai.Dag;
using Bonsai.Expressions;
using Bonsai.ML.Tests.Utilities;
using Bonsai.ML.Torch.NeuralNets;
using Bonsai.Reactive;
using System.Reactive.Linq;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using TorchSharp;
using static TorchSharp.torch;
using Linear = Bonsai.ML.Torch.NeuralNets.Linear.Linear;
using Loss = Bonsai.ML.Torch.NeuralNets.Loss;
using Optimizer = Bonsai.ML.Torch.NeuralNets.Optimizer;
using Activation = Bonsai.ML.Torch.NeuralNets.ActivationFunction;

namespace Bonsai.ML.Torch.Tests;

using GraphNode = Node<ExpressionBuilder, ExpressionBuilderArgument>;

[TestClass]
public class WorkflowModuleTests
{
    static LinearModuleBuilder LinearLayer(long inputSize, long outputSize)
    {
        return new LinearModuleBuilder { LinearModule = new Linear { InputSize = inputSize, OutputSize = outputSize } };
    }

    static GraphNode Member(ExpressionBuilderGraph workflow, string selector, GraphNode input)
    {
        return workflow.Add(new MemberSelectorBuilder { Selector = selector }, input);
    }

    // A sequence of tensors of ones, one for each step
    static GraphNode AddTensors(ExpressionBuilderGraph workflow, int count, params long[] size)
    {
        var range = workflow.Add(new Bonsai.Reactive.Range { Start = 0, Count = count });
        return workflow.Add(new Ones { Size = size }, range);
    }

    // A module which takes an array of numbers and returns an array of numbers
    static CreateModule CreateArrayModule()
    {
        var module = new CreateModule { Name = "ArrayModule" };
        var input = module.Workflow.Add(new WorkflowInputBuilder<float[]>());
        var tensor = module.Workflow.Add(new ToTensor(), input);
        var linear = module.Workflow.Add(LinearLayer(3, 2), tensor);
        module.Workflow.Output(module.Workflow.Add(new ConvertToArray { Type = ScalarType.Float32 }, linear));
        return module;
    }

    // A module with two inputs which returns a linear function of their sum
    static CreateModule CreateSumModule()
    {
        var module = new CreateModule { Name = "SumModule" };
        var first = module.Workflow.Add(new WorkflowInputBuilder { Index = 0 });
        var second = module.Workflow.Add(new WorkflowInputBuilder { Index = 1 });
        var sum = module.Workflow.Add(new AddBuilder(), module.Workflow.Add(new Zip(), first, second));
        module.Workflow.Output(module.Workflow.Add(LinearLayer(4, 1), sum));
        return module;
    }

    // A module which responds to each input after a delay
    static CreateModule CreateDelayedModule()
    {
        var module = new CreateModule { Name = "DelayedModule" };
        var input = module.Workflow.Add(new WorkflowInputBuilder());
        var delay = module.Workflow.Add(new Delay { DueTime = TimeSpan.FromMilliseconds(20) }, input);
        module.Workflow.Output(module.Workflow.Add(LinearLayer(4, 2), delay));
        return module;
    }

    // A module which multiplies its input by a parameter and adds a buffer
    static CreateModule CreateScaleModule()
    {
        var module = new CreateModule { Name = "ScaleModule" };
        var graph = module.Workflow;
        var scale = graph.Add(new RegisterParameter { Name = "scale" }, graph.Add(new Ones { Size = [1] }));
        var offset = graph.Add(new RegisterBuffer { Name = "offset" }, graph.Add(new Zeros { Size = [1] }));
        var input = graph.Add(new WorkflowInputBuilder());
        var scaled = graph.Add(new MultiplyBuilder(), graph.Add(new WithLatestFrom(), input, scale));
        graph.Output(graph.Add(new AddBuilder(), graph.Add(new WithLatestFrom(), scaled, offset)));
        return module;
    }

    static CreateModule CreateResidualBlock(long size, string name = "Residual")
    {
        var module = new CreateModule { Name = name };
        var input = module.Workflow.Add(new WorkflowInputBuilder());
        var linear = module.Workflow.Add(LinearLayer(size, size), input);
        var activation = module.Workflow.Add(new ActivationFunctionBuilder { ActivationFunction = new Activation.Tanh() }, linear);
        module.Workflow.Output(module.Workflow.Add(new AddBuilder(), module.Workflow.Add(new Zip(), input, activation)));
        return module;
    }

    [TestMethod]
    public void CreateModule_DeclaredInputType_TakesAndReturnsArrays()
    {
        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(CreateArrayModule()));
        var module = workflow.RoundTrip().Run<nn.Module<float[], float[]>>().Single();
        Assert.AreEqual(2, module.call([1, 2, 3]).Length);
        Assert.AreEqual(2, module.parameters().Count());
    }

    [TestMethod]
    public void CreateModule_ConnectedInput_TakesTypeOfInput()
    {
        var module = new CreateModule();
        var input = module.Workflow.Add(new WorkflowInputBuilder());
        module.Workflow.Output(module.Workflow.Add(new ToTensor(), input));

        var workflow = new ExpressionBuilderGraph();
        var range = workflow.Add(new Bonsai.Reactive.Range { Start = 1, Count = 3 });
        workflow.Output(workflow.Add(module, range));
        var result = workflow.Run<Tensor>();
        CollectionAssert.AreEqual(new[] { 1, 2, 3 }, result.Select(value => value.ToInt32()).ToArray());
    }

    // A module which converts its input into a tensor, with no declared input type
    static CreateModule CreateConversionModule()
    {
        var module = new CreateModule { Name = "Conversion" };
        var input = module.Workflow.Add(new WorkflowInputBuilder());
        module.Workflow.Output(module.Workflow.Add(new ToTensor(), input));
        return module;
    }

    [TestMethod]
    public void FreezeInputTypes_AfterRemovingConnection_KeepsTypeOfInput()
    {
        var module = CreateConversionModule();
        var connected = new ExpressionBuilderGraph();
        var range = connected.Add(new Bonsai.Reactive.Range { Start = 1, Count = 3 });
        connected.Output(connected.Add(module, range));
        connected.Build();

        Assert.IsFalse(module.FreezeInputTypes);
        module.FreezeInputTypes = true;
        Assert.IsTrue(module.FreezeInputTypes);
        Assert.AreEqual(1, module.ArgumentRange.UpperBound);

        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(module));
        var result = workflow.RoundTrip().Run<nn.Module<int, Tensor>>().Single();
        Assert.AreEqual(5, result.call(5).ToInt32());
    }

    [TestMethod]
    public void FreezeInputTypes_SetToFalse_TakesTypeFromConnectionAgain()
    {
        var module = CreateConversionModule();
        var connected = new ExpressionBuilderGraph();
        connected.Output(connected.Add(module, connected.Add(new Bonsai.Reactive.Range { Start = 1, Count = 3 })));
        connected.Build();
        module.FreezeInputTypes = true;
        module.FreezeInputTypes = false;
        Assert.IsFalse(module.FreezeInputTypes);

        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(module));
        Assert.IsInstanceOfType<nn.Module<Tensor, Tensor>>(workflow.Run<object>().Single());
    }

    [TestMethod]
    public void FreezeInputTypes_BeforeWorkflowIsBuilt_Throws()
    {
        var module = CreateConversionModule();
        Assert.ThrowsException<InvalidOperationException>(() => module.FreezeInputTypes = true);
    }

    [TestMethod]
    public void FreezeInputTypes_InputWithInspector_KeepsInspectorAndConnections()
    {
        var module = new CreateModule();
        var input = module.Workflow.Add(new InspectBuilder(new WorkflowInputBuilder()));
        var output = module.Workflow.Add(new InspectBuilder(new CombinatorBuilder { Combinator = new ToTensor() }));
        module.Workflow.AddEdge(input, output, new ExpressionBuilderArgument());
        module.Workflow.Add(new WorkflowOutputBuilder(), output);

        var connected = new ExpressionBuilderGraph();
        connected.Output(connected.Add(module, connected.Add(new Bonsai.Reactive.Range { Start = 1, Count = 3 })));
        connected.Build();
        module.FreezeInputTypes = true;

        var frozen = module.Workflow[0];
        Assert.IsInstanceOfType<InspectBuilder>(frozen.Value);
        Assert.IsInstanceOfType<WorkflowInputBuilder<int>>(ExpressionBuilder.Unwrap(frozen.Value));
        Assert.AreSame(output, frozen.Successors.Single().Target);
        Assert.AreEqual(3, module.Workflow.Count);
    }

    [TestMethod]
    public void CreateModule_TwoInputs_CreatesModuleWithTwoArguments()
    {
        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(CreateSumModule()));
        var module = workflow.RoundTrip().Run<nn.Module<Tensor, Tensor, Tensor>>().Single();

        var linear = (nn.Module<Tensor, Tensor>)module.children().Single();
        var expected = linear.call(ones(3, 4) + full(new long[] { 3, 4 }, 2f));
        Assert.IsTrue(module.call(ones(3, 4), full(new long[] { 3, 4 }, 2f)).allclose(expected));
        Assert.IsTrue(module.call(ones(3, 4), zeros(3, 4)).allclose(linear.call(ones(3, 4))));
    }

    [TestMethod]
    public void CreateModule_TwoConnectedInputs_AppliesModuleToSequences()
    {
        var workflow = new ExpressionBuilderGraph();
        var first = AddTensors(workflow, 3, 2, 4);
        var second = AddTensors(workflow, 3, 2, 4);
        workflow.Output(workflow.Add(CreateSumModule(), first, second));
        var result = workflow.Run<Tensor>();
        Assert.AreEqual(3, result.Count);
        CollectionAssert.AreEqual(new long[] { 2, 1 }, result[0].shape);
    }

    [TestMethod]
    public void Forward_NamedModuleWithTwoInputs_TakesPairs()
    {
        var workflow = new ExpressionBuilderGraph();
        workflow.Subject("Model", workflow.Add(CreateSumModule()));
        var pairs = workflow.Add(new Zip(), AddTensors(workflow, 3, 2, 4), AddTensors(workflow, 3, 2, 4));
        workflow.Output(workflow.Add(new ForwardBuilder { Name = "Model" }, pairs));
        var result = workflow.RoundTrip().Run<Tensor>();
        Assert.AreEqual(3, result.Count);
        CollectionAssert.AreEqual(new long[] { 2, 1 }, result[0].shape);
    }

    // A module which returns its inputs as a tuple
    static CreateModule CreateTupleModule(int inputCount)
    {
        var module = new CreateModule { Name = "TupleModule" };
        var inputs = Enumerable.Range(0, inputCount)
            .Select(index => module.Workflow.Add(new WorkflowInputBuilder { Index = index }))
            .ToArray();
        module.Workflow.Output(module.Workflow.Add(new Zip(), inputs));
        return module;
    }

    // One sequence of tensors for each input, where the length of the tensors identifies the input
    static GraphNode[] AddInputs(ExpressionBuilderGraph workflow, int inputCount)
    {
        return Enumerable.Range(1, inputCount).Select(length => AddTensors(workflow, 3, length)).ToArray();
    }

    static void AssertInputOrder(IList<object> result, int inputCount)
    {
        Assert.AreEqual(3, result.Count);
        var tuple = (ITuple)result[0];
        Assert.AreEqual(inputCount, tuple.Length);
        for (int i = 0; i < inputCount; i++)
        {
            CollectionAssert.AreEqual(new long[] { i + 1 }, ((Tensor)tuple[i]).shape);
        }
    }

    [TestMethod]
    [DataRow(4)]
    [DataRow(5)]
    [DataRow(6)]
    public void CreateModule_ManyInputs_CreatesModuleWithOneArgumentForEachInput(int inputCount)
    {
        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(CreateTupleModule(inputCount)));
        var module = workflow.RoundTrip().Run<nn.Module>().Single();

        var arguments = Enumerable.Range(1, inputCount).Select(length => (object)ones(length)).ToArray();
        var call = module.GetType().GetMethods().Single(method =>
            method.Name == "call" && method.GetParameters().Length == inputCount);
        var result = (ITuple)call.Invoke(module, arguments);
        Assert.AreEqual(inputCount, result.Length);
        for (int i = 0; i < inputCount; i++)
        {
            Assert.AreSame(arguments[i], result[i]);
        }
    }

    [TestMethod]
    [DataRow(4)]
    [DataRow(5)]
    [DataRow(6)]
    public void CreateModule_ManyConnectedInputs_AppliesModuleToSequences(int inputCount)
    {
        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(CreateTupleModule(inputCount), AddInputs(workflow, inputCount)));
        AssertInputOrder(workflow.Run<object>(), inputCount);
    }

    [TestMethod]
    [DataRow(4)]
    [DataRow(5)]
    [DataRow(6)]
    public void Forward_NamedModuleWithManyInputs_TakesTuples(int inputCount)
    {
        var workflow = new ExpressionBuilderGraph();
        workflow.Subject("Model", workflow.Add(CreateTupleModule(inputCount)));
        var tuples = workflow.Add(new Zip(), AddInputs(workflow, inputCount));
        workflow.Output(workflow.Add(new ForwardBuilder { Name = "Model" }, tuples));
        AssertInputOrder(workflow.RoundTrip().Run<object>(), inputCount);
    }

    [TestMethod]
    public void CreateModule_TooManyInputs_CannotBeBuilt()
    {
        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(CreateTupleModule(7)));
        var exception = Assert.ThrowsException<WorkflowBuildException>(() => workflow.Run<object>());
        StringAssert.Contains(exception.Message, "up to 6");
    }

    [TestMethod]
    public void WorkflowModule_AsynchronousWorkflow_CannotBeCalled()
    {
        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(CreateDelayedModule()));
        var module = workflow.Run<nn.Module<Tensor, Tensor>>().Single();
        var exception = Assert.ThrowsException<InvalidOperationException>(() => module.call(ones(3, 4)));
        StringAssert.Contains(exception.Message, "asynchronously");
    }

    [TestMethod]
    public void Forward_AsynchronousWorkflow_EmitsEveryOutput()
    {
        var workflow = new ExpressionBuilderGraph();
        workflow.Subject("Model", workflow.Add(CreateDelayedModule()));
        workflow.Output(workflow.Add(new ForwardBuilder { Name = "Model" }, AddTensors(workflow, 3, 5, 4)));
        var result = workflow.RoundTrip().Run<Tensor>();
        Assert.AreEqual(3, result.Count);
        CollectionAssert.AreEqual(new long[] { 5, 2 }, result[0].shape);
    }

    [TestMethod]
    public void Forward_WorkflowCombiningConsecutiveInputs_EmitsOneOutputLessThanInputs()
    {
        // The module returns the difference between each input and the input before it
        var module = new CreateModule { Name = "Difference" };
        var input = module.Workflow.Add(new WorkflowInputBuilder());
        var previous = module.Workflow.Add(new Zip(), module.Workflow.Add(new Skip { Count = 1 }, input), input);
        module.Workflow.Output(module.Workflow.Add(new SubtractBuilder(), previous));

        var workflow = new ExpressionBuilderGraph();
        workflow.Subject("Model", workflow.Add(module));
        var range = workflow.Add(new Bonsai.Reactive.Range { Start = 0, Count = 4 });
        var squares = workflow.Add(new MultiplyBuilder(), workflow.Add(new Zip(), range, range));
        workflow.Output(workflow.Add(new ForwardBuilder { Name = "Model" }, workflow.Add(new ToTensor(), squares)));
        var result = workflow.Run<Tensor>();
        CollectionAssert.AreEqual(new[] { 1, 3, 5 }, result.Select(value => value.ToInt32()).ToArray());
    }

    [TestMethod]
    public void Forward_NamedWorkflowModule_SharesComponentsBetweenSubscriptions()
    {
        var workflow = new ExpressionBuilderGraph();
        workflow.Subject("Model", workflow.Add(CreateResidualBlock(4)));
        var first = workflow.Add(new ForwardBuilder { Name = "Model" }, AddTensors(workflow, 2, 3, 4));
        var second = workflow.Add(new ForwardBuilder { Name = "Model" }, AddTensors(workflow, 2, 3, 4));
        workflow.Output(workflow.Add(new Zip(), first, second));

        var result = workflow.Run<Tuple<Tensor, Tensor>>();
        Assert.AreEqual(2, result.Count);
        Assert.IsTrue(result[0].Item1.allclose(result[0].Item2));
    }

    [TestMethod]
    public void WorkflowModule_AppliedToSequences_SharesComponentsWithCalls()
    {
        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(CreateResidualBlock(4)));
        var module = workflow.Run<WorkflowModule<Tensor, Tensor>>().Single();

        var expected = module.call(ones(3, 4));
        var first = module.Process(Observable.Return(ones(3, 4))).ToList().Wait().Single();
        var second = module.Process(Observable.Repeat(ones(3, 4), 2)).ToList().Wait();
        Assert.IsTrue(first.allclose(expected));
        Assert.AreEqual(2, second.Count);
        Assert.IsTrue(second[1].allclose(expected));
        Assert.AreEqual(2, module.children().Count());
        Assert.AreEqual(2, module.parameters().Count());
    }

    [TestMethod]
    public void RegisterParameter_InsideModule_RegistersParameterAndBuffer()
    {
        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(CreateScaleModule()));
        var module = workflow.RoundTrip().Run<WorkflowModule<Tensor, Tensor>>().Single();

        CollectionAssert.AreEqual(new[] { "scale" }, module.named_parameters().Select(parameter => parameter.name).ToArray());
        CollectionAssert.AreEqual(new[] { "offset" }, module.named_buffers().Select(buffer => buffer.name).ToArray());
        CollectionAssert.AreEquivalent(new[] { "scale", "offset" }, module.state_dict().Keys);
        Assert.IsTrue(module.get_parameter("scale").requires_grad);

        using (no_grad())
        {
            module.get_parameter("scale").fill_(3);
            module.get_buffer("offset").fill_(1);
        }

        Assert.AreEqual(4, module.call(ones(1)).ToSingle());
        Assert.AreEqual(4, module.Process(Observable.Return(ones(1))).ToList().Wait().Single().ToSingle());
        Assert.AreEqual(1, module.parameters().Count());
    }

    [TestMethod]
    public void RegisterParameter_ModuleConvertedToAnotherType_UsesConvertedParameter()
    {
        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(CreateScaleModule()));
        var module = workflow.Run<WorkflowModule<Tensor, Tensor>>().Single();

        module.to(ScalarType.Float64);
        using (no_grad())
        {
            module.get_parameter("scale").fill_(5);
        }

        var result = module.call(ones(1, dtype: ScalarType.Float64));
        Assert.AreEqual(ScalarType.Float64, result.dtype);
        Assert.AreEqual(5, result.ToDouble());
    }

    static ScalarType[] ParameterTypes(nn.Module module)
    {
        return module.parameters().Select(parameter => parameter.dtype).Distinct().ToArray();
    }

    // Adds an operator which moves the module to the workflow of the module
    static GraphNode Move(CreateModule module, ScalarType? type = null)
    {
        return module.Workflow.Add(new SetModuleAttributes { Type = type });
    }

    // A device created in the workflow, mapped to the property of the operator it is connected to
    static GraphNode MapDevice(ExpressionBuilderGraph workflow)
    {
        var mapping = new PropertyMappingBuilder();
        mapping.PropertyMappings.Add(new PropertyMapping { Name = nameof(SetModuleAttributes.Device) });
        return workflow.Add(mapping, workflow.Add(new InitializeTorchDevice()));
    }

    // A module whose workflow contains a linear layer followed by another module
    static CreateModule CreateNestedModule(CreateModule inner)
    {
        var module = new CreateModule { Name = "Outer" };
        var input = module.Workflow.Add(new WorkflowInputBuilder());
        var linear = module.Workflow.Add(LinearLayer(4, 4), input);
        module.Workflow.Output(module.Workflow.Add(inner, linear));
        return module;
    }

    [TestMethod]
    public void SetModuleAttributes_WithType_ConvertsParametersAndBuffers()
    {
        var scale = CreateScaleModule();
        Move(scale, ScalarType.Float64);
        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(scale));
        var module = workflow.RoundTrip().Run<WorkflowModule<Tensor, Tensor>>().Single();

        Assert.AreEqual(ScalarType.Float64, module.get_parameter("scale").dtype);
        Assert.AreEqual(ScalarType.Float64, module.get_buffer("offset").dtype);
        Assert.AreEqual(ScalarType.Float64, module.call(ones(1, dtype: ScalarType.Float64)).dtype);
    }

    [TestMethod]
    public void CreateModule_WithoutSetModuleAttributes_KeepsTypeOfComponents()
    {
        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(CreateResidualBlock(4)));
        var module = workflow.RoundTrip().Run<WorkflowModule<Tensor, Tensor>>().Single();
        CollectionAssert.AreEqual(new[] { ScalarType.Float32 }, ParameterTypes(module));
    }

    [TestMethod]
    public void SetModuleAttributes_ModuleWithConnectedInput_AppliesConvertedModule()
    {
        var block = CreateResidualBlock(4);
        Move(block, ScalarType.Float64);
        var workflow = new ExpressionBuilderGraph();
        var range = workflow.Add(new Bonsai.Reactive.Range { Start = 0, Count = 3 });
        var tensors = workflow.Add(new Ones { Size = [2, 4], Type = ScalarType.Float64 }, range);
        workflow.Output(workflow.Add(block, tensors));
        var result = workflow.RoundTrip().Run<Tensor>();
        Assert.AreEqual(3, result.Count);
        Assert.AreEqual(ScalarType.Float64, result[0].dtype);
    }

    [TestMethod]
    public void SetModuleAttributes_ModuleAfterModule_ConvertsOnlyItsOwnPart()
    {
        var block = CreateResidualBlock(4);
        Move(block, ScalarType.Float64);
        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(block, workflow.Add(LinearLayer(4, 4))));
        var parts = workflow.Run<TorchSharp.Modules.Sequential>().Single().children().ToArray();
        Assert.AreEqual(2, parts.Length);
        CollectionAssert.AreEqual(new[] { ScalarType.Float32 }, ParameterTypes(parts[0]));
        CollectionAssert.AreEqual(new[] { ScalarType.Float64 }, ParameterTypes(parts[1]));
    }

    [TestMethod]
    public void SetModuleAttributes_TriggeredModule_ConvertsEveryModule()
    {
        var block = new CreateModule { Name = "Block" };
        Move(block, ScalarType.Float64);
        var input = block.Workflow.Add(new WorkflowInputBuilder<Tensor>());
        block.Workflow.Output(block.Workflow.Add(LinearLayer(4, 2), input));

        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(block, workflow.Add(new Bonsai.Reactive.Range { Start = 0, Count = 2 })));
        var modules = workflow.Run<nn.Module<Tensor, Tensor>>();
        Assert.AreEqual(2, modules.Count);
        Assert.AreNotSame(modules[0], modules[1]);
        CollectionAssert.AreEqual(new[] { ScalarType.Float64 }, ParameterTypes(modules[0]));
        CollectionAssert.AreEqual(new[] { ScalarType.Float64 }, ParameterTypes(modules[1]));
    }

    [TestMethod]
    public void SetModuleAttributes_ModuleContainingModule_ConvertsNestedModule()
    {
        var inner = CreateResidualBlock(4, "Inner");
        Move(inner, ScalarType.Float32);
        var outer = CreateNestedModule(inner);
        Move(outer, ScalarType.Float64);
        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(outer));
        var module = workflow.RoundTrip().Run<WorkflowModule<Tensor, Tensor>>().Single();

        Assert.AreEqual(4, module.parameters().Count());
        CollectionAssert.AreEqual(new[] { ScalarType.Float64 }, ParameterTypes(module));
        Assert.AreEqual(ScalarType.Float64, module.call(ones(3, 4, dtype: ScalarType.Float64)).dtype);
    }

    [TestMethod]
    public void SetModuleAttributes_NestedModule_ConvertsOnlyNestedModule()
    {
        var inner = CreateResidualBlock(4, "Inner");
        Move(inner, ScalarType.Float64);
        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(CreateNestedModule(inner)));
        var module = workflow.Run<WorkflowModule<Tensor, Tensor>>().Single();

        var children = module.named_children().ToArray();
        Assert.AreEqual(2, children.Length);
        foreach (var (name, child) in children)
        {
            var expected = name == "Inner" ? ScalarType.Float64 : ScalarType.Float32;
            CollectionAssert.AreEqual(new[] { expected }, ParameterTypes(child));
        }
    }

    [TestMethod]
    public void SetModuleAttributes_ExternalizedDevice_IsMappedThroughCreateModule()
    {
        var block = CreateResidualBlock(4);
        var moveNode = Move(block, ScalarType.Float64);
        var externalized = new ExternalizedMappingBuilder();
        externalized.ExternalizedProperties.Add(new ExternalizedMapping { Name = nameof(SetModuleAttributes.Device) });
        block.Workflow.AddEdge(block.Workflow.Add(externalized), moveNode, new ExpressionBuilderArgument());

        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(block, MapDevice(workflow)));

        var module = workflow.Run<WorkflowModule<Tensor, Tensor>>().Single();
        var move = (SetModuleAttributes)ExpressionBuilder.GetWorkflowElement(moveNode.Value);
        Assert.AreEqual(DeviceType.CPU, move.Device.type);
        CollectionAssert.AreEqual(new[] { ScalarType.Float64 }, ParameterTypes(module));
        Assert.IsTrue(module.parameters().All(parameter => parameter.device_type == DeviceType.CPU));
        Assert.AreEqual(ScalarType.Float64, module.call(ones(3, 4, dtype: ScalarType.Float64)).dtype);

        module = workflow.RoundTrip().Run<WorkflowModule<Tensor, Tensor>>().Single();
        CollectionAssert.AreEqual(new[] { ScalarType.Float64 }, ParameterTypes(module));
    }

    [TestMethod]
    public void SetModuleAttributes_OutsideModule_Throws()
    {
        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(new SetModuleAttributes { Type = ScalarType.Float64 }));
        var exception = Assert.ThrowsException<InvalidOperationException>(() => workflow.Run<ModuleAttributes>());
        StringAssert.Contains(exception.Message, "inside the workflow of a module");
    }

    // The attributes of the module shared inside its workflow, mapped to the properties of the operator they are connected to
    static GraphNode MapAttributes(ExpressionBuilderGraph workflow, params string[] names)
    {
        var mapping = new PropertyMappingBuilder();
        foreach (var name in names)
        {
            mapping.PropertyMappings.Add(new PropertyMapping { Name = name, Selector = name });
        }

        return workflow.Add(mapping, workflow.Add(new SubscribeSubject { Name = "Attributes" }));
    }

    // A module which gives its input and a tensor created in its workflow the device and data type of the module
    static CreateModule CreateAttributesModule(ScalarType? type = null)
    {
        var module = new CreateModule { Name = "Attributes" };
        var graph = module.Workflow;
        graph.Subject("Attributes", graph.Add(new SetModuleAttributes { Type = type }));
        var input = graph.Add(new WorkflowInputBuilder());
        var converted = graph.Add(new ConvertScalarType(), input, MapAttributes(graph, nameof(ModuleAttributes.Type)));
        var moved = graph.Add(new ToDevice(), converted, MapAttributes(graph, nameof(ModuleAttributes.Device)));
        var constant = graph.Add(new Ones { Size = [1] }, MapAttributes(graph, nameof(ModuleAttributes.Device), nameof(ModuleAttributes.Type)));
        graph.Output(graph.Add(new WithLatestFrom(), moved, constant));
        return module;
    }

    static void AssertType(ScalarType expected, Tuple<Tensor, Tensor> result)
    {
        Assert.AreEqual(expected, result.Item1.dtype);
        Assert.AreEqual(expected, result.Item2.dtype);
        Assert.AreEqual(DeviceType.CPU, result.Item1.device_type);
        Assert.AreEqual(DeviceType.CPU, result.Item2.device_type);
    }

    [TestMethod]
    public void SetModuleAttributes_WithType_EmitsTypeToOperatorsInWorkflow()
    {
        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(CreateAttributesModule(ScalarType.Float64)));
        var module = workflow.RoundTrip().Run<WorkflowModule<Tensor, Tuple<Tensor, Tensor>>>().Single();
        AssertType(ScalarType.Float64, module.call(ones(2)));
    }

    [TestMethod]
    public void SetModuleAttributes_WithoutDeviceOrType_EmitsDefaults()
    {
        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(CreateAttributesModule()));
        var module = workflow.RoundTrip().Run<WorkflowModule<Tensor, Tuple<Tensor, Tensor>>>().Single();
        AssertType(ScalarType.Float32, module.call(ones(2, dtype: ScalarType.Float64)));
    }

    [TestMethod]
    public void SetModuleAttributes_ModuleMovedAfterCreation_EmitsNewType()
    {
        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(CreateAttributesModule(ScalarType.Float64)));
        var module = workflow.RoundTrip().Run<WorkflowModule<Tensor, Tuple<Tensor, Tensor>>>().Single();

        module.to(ScalarType.Float32);
        AssertType(ScalarType.Float32, module.call(ones(2, dtype: ScalarType.Float64)));
        AssertType(ScalarType.Float32, module.Process(Observable.Return(ones(2, dtype: ScalarType.Float64))).ToList().Wait().Single());
    }

    [TestMethod]
    public void SetModuleAttributes_ModuleWithConnectedInput_EmitsTypeToOperatorsInWorkflow()
    {
        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(CreateAttributesModule(ScalarType.Float64), AddTensors(workflow, 3, 2)));
        var results = workflow.RoundTrip().Run<Tuple<Tensor, Tensor>>();
        Assert.AreEqual(3, results.Count);
        foreach (var result in results)
        {
            AssertType(ScalarType.Float64, result);
        }
    }

    [TestMethod]
    public void SetModuleAttributes_NestedModuleMovedWithParent_EmitsTypeOfParent()
    {
        var outer = CreateNestedModule(CreateAttributesModule());
        Move(outer, ScalarType.Float64);
        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(outer));
        var module = workflow.RoundTrip().Run<WorkflowModule<Tensor, Tuple<Tensor, Tensor>>>().Single();
        AssertType(ScalarType.Float64, module.call(ones(3, 4, dtype: ScalarType.Float64)));
    }

    // A module which registers a module loaded by the specified operator and calls it through a subject
    static CreateModule CreateLoadedModule(object load, ScalarType? type)
    {
        var module = new CreateModule { Name = "Loaded" };
        var graph = module.Workflow;
        Move(module, type);
        graph.Subject("Backbone", graph.Add(new RegisterModule { Name = "backbone" }, graph.Add(load)));
        var input = graph.Add(new WorkflowInputBuilder());
        graph.Output(graph.Add(new ForwardBuilder { Name = "Backbone" }, input));
        return module;
    }

    // The names of the children, own parameters, own buffers and state of a module
    static string Components(nn.Module module)
    {
        return string.Join(" ", module.named_children().Select(child => child.name)
            .Concat(module.named_parameters(recurse: false).Select(parameter => parameter.name))
            .Concat(module.named_buffers(recurse: false).Select(buffer => buffer.name))
            .Append(module.state_dict().Count.ToString()));
    }

    [TestMethod]
    public void CreateModule_WorkflowSubscribedAgain_RegistersEachComponentOnce()
    {
        var created = new CreateModule { Name = "Components" };
        var graph = created.Workflow;
        var scale = graph.Add(new RegisterParameter { Name = "scale" }, graph.Add(new Ones { Size = [1] }));
        var offset = graph.Add(new RegisterBuffer { Name = "offset" }, graph.Add(new Zeros { Size = [1] }));
        var load = new LoadScriptModule { ScriptModulePath = scriptModulePath.Value };
        graph.Subject("Backbone", graph.Add(new RegisterModule { Name = "backbone" }, graph.Add(load)));
        var chain = graph.Add(LinearLayer(2, 2), graph.Add(LinearLayer(2, 2)));
        graph.Subject("Head", graph.Add(new RegisterModule { Name = "head" }, chain));
        var input = graph.Add(new WorkflowInputBuilder());
        var head = graph.Add(new ForwardBuilder { Name = "Head" }, graph.Add(LinearLayer(2, 2), input));
        var backbone = graph.Add(new ForwardBuilder { Name = "Backbone" }, head);
        var scaled = graph.Add(new MultiplyBuilder(), graph.Add(new WithLatestFrom(), backbone, scale));
        graph.Output(graph.Add(new AddBuilder(), graph.Add(new WithLatestFrom(), scaled, offset)));

        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(created));
        var module = workflow.RoundTrip().Run<WorkflowModule<Tensor, Tensor>>().Single();
        var components = Components(module);
        Assert.AreEqual(5, module.named_children().Count());

        module.call(ones(3, 2));
        Assert.AreEqual(components, Components(module));

        module.Process(Observable.Return(ones(3, 2))).ToList().Wait();
        module.Process(Observable.Return(ones(3, 2))).ToList().Wait();
        Assert.AreEqual(components, Components(module));

        module.to(ScalarType.Float64);
        module.to(ScalarType.Float32);
        Assert.AreEqual(components, Components(module));
        module.call(ones(3, 2));
        Assert.AreEqual(components, Components(module));
    }

    // An operator which creates a new layer each time it is subscribed to, as an operator declared outside the library does
    [Combinator]
    public class LayerSource
    {
        public List<TorchSharp.Modules.Linear> Layers { get; } = [];

        public IObservable<TorchSharp.Modules.Linear> Process()
        {
            return Observable.Defer(() =>
            {
                var layer = nn.Linear(2, 2);
                Layers.Add(layer);
                return Observable.Return(layer);
            });
        }
    }

    // A sequence of sequences, each of which creates a module with one layer when it is subscribed to
    static GraphNode AddModuleFactory(ExpressionBuilderGraph workflow, GraphNode trigger)
    {
        var inner = new CreateModule { Name = "Inner" };
        inner.Workflow.Output(inner.Workflow.Add(LinearLayer(2, 2), inner.Workflow.Add(new WorkflowInputBuilder())));
        var factory = new CreateObservable();
        factory.Workflow.Add(new WorkflowInputBuilder());
        factory.Workflow.Output(factory.Workflow.Add(inner));
        return workflow.Add(factory, trigger);
    }

    static string[] ChildNames(nn.Module module)
    {
        return [.. module.named_children().Select(child => child.name)];
    }

    [TestMethod]
    public void RegisterModule_SourceCreatingModuleForEachSubscription_RegistersOneChild()
    {
        var source = new LayerSource();
        var created = new CreateModule { Name = "Custom" };
        var graph = created.Workflow;
        graph.Subject("Layer", graph.Add(new RegisterModule { Name = "custom" }, graph.Add(source)));
        graph.Output(graph.Add(new ForwardBuilder { Name = "Layer" }, graph.Add(new WorkflowInputBuilder())));

        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(created));
        var module = workflow.Run<WorkflowModule<Tensor, Tensor>>().Single();
        var layer = source.Layers[0];

        // Every subscription to the workflow computes with the layer which was registered
        module.Process(Observable.Return(ones(3, 2))).ToList().Wait();
        var output = module.Process(Observable.Return(ones(3, 2))).ToList().Wait().Single();
        Assert.AreEqual(3, source.Layers.Count);
        CollectionAssert.AreEqual(new[] { "custom" }, ChildNames(module));
        Assert.AreEqual(2, module.parameters().Count());
        Assert.IsTrue(output.allclose(layer.call(ones(3, 2))));
        Assert.IsTrue(module.call(ones(3, 2)).allclose(output));

        module.to(ScalarType.Float64);
        CollectionAssert.AreEqual(new[] { "custom" }, ChildNames(module));
        Assert.AreEqual(ScalarType.Float64, layer.weight.dtype);
        Assert.AreEqual(ScalarType.Float64, module.call(ones(3, 2, dtype: ScalarType.Float64)).dtype);
    }

    [TestMethod]
    public void CreateModule_InsideCreateObservable_CreatesIndependentModules()
    {
        var workflow = new ExpressionBuilderGraph();
        var factory = AddModuleFactory(workflow, workflow.Add(new Bonsai.Reactive.Range { Start = 0, Count = 3 }));
        workflow.Output(workflow.Add(new Merge(), factory));

        var modules = workflow.RoundTrip().Run<WorkflowModule<Tensor, Tensor>>();
        Assert.AreEqual(3, modules.Distinct().Count());
        Assert.AreEqual(6, modules.SelectMany(module => module.parameters()).Select(parameter => parameter.Handle).Distinct().Count());

        // Applying and converting one of the modules leaves the others as they were
        modules[0].Process(Observable.Return(ones(3, 2))).ToList().Wait();
        modules[0].to(ScalarType.Float64);
        foreach (var module in modules)
        {
            CollectionAssert.AreEqual(new[] { "0" }, ChildNames(module));
            Assert.AreEqual(2, module.parameters().Count());
        }

        CollectionAssert.AreEqual(
            new[] { ScalarType.Float64, ScalarType.Float32, ScalarType.Float32 },
            modules.Select(module => module.parameters().First().dtype).ToArray());
    }

    [TestMethod]
    public void CreateModule_ModuleCreatedForEachInput_IsNotAChild()
    {
        // The module returns a new module for each of its inputs
        var created = new CreateModule { Name = "Outer" };
        var graph = created.Workflow;
        graph.Output(graph.Add(new Merge(), AddModuleFactory(graph, graph.Add(new WorkflowInputBuilder()))));

        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(created));
        var module = workflow.RoundTrip().Run<WorkflowModule<Tensor, WorkflowModule<Tensor, Tensor>>>().Single();
        var first = module.call(ones(3, 2));
        var second = module.Process(Observable.Return(ones(3, 2))).ToList().Wait().Single();
        Assert.AreNotSame(first, second);
        Assert.AreEqual(0, ChildNames(module).Length);

        module.to(ScalarType.Float64);
        Assert.AreEqual(0, ChildNames(module).Length);
        Assert.AreEqual(ScalarType.Float32, first.parameters().First().dtype);
    }

    [TestMethod]
    public void CreateModule_ModuleCreatedAfterModuleIsBuilt_IsNotAChild()
    {
        // The sequence which creates the nested modules emits after the workflow of the module has been subscribed to
        var created = new CreateModule { Name = "Outer" };
        var graph = created.Workflow;
        graph.Add(new Merge(), AddModuleFactory(graph, graph.Add(new Bonsai.Reactive.Range { Start = 0, Count = 2 })));
        graph.Output(graph.Add(LinearLayer(2, 2), graph.Add(new WorkflowInputBuilder())));

        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(created));
        var module = workflow.RoundTrip().Run<WorkflowModule<Tensor, Tensor>>().Single();
        CollectionAssert.AreEqual(new[] { "0" }, ChildNames(module));

        module.Process(Observable.Return(ones(3, 2))).ToList().Wait();
        CollectionAssert.AreEqual(new[] { "0" }, ChildNames(module));

        // Moving the module subscribes to its workflow again, which does not add the nested modules to it
        module.to(ScalarType.Float64);
        CollectionAssert.AreEqual(new[] { "0" }, ChildNames(module));
        Assert.AreEqual(2, module.parameters().Count());
        Assert.AreEqual(ScalarType.Float64, module.call(ones(3, 2, dtype: ScalarType.Float64)).dtype);
    }

    // A linear layer with two inputs and one output, saved as a TorchScript module. TorchSharp cannot
    // create script modules, so the file is created with Python the first time a test needs it.
    static readonly Lazy<string> scriptModulePath = new(() =>
    {
        var directory = AppContext.BaseDirectory;
        var path = Path.Combine(directory, "Linear.pt");
        if (!File.Exists(path))
        {
            var python = RuntimeInformation.IsOSPlatform(OSPlatform.Windows) ? "python" : "python3";
            ProcessHelper.RunProcess(python, $"\"{Path.Combine(directory, "bootstrap_test_environment.py")}\"");
        }

        Assert.IsTrue(File.Exists(path), "The script module could not be created, which requires Python 3. The output of the test has the details.");
        return path;
    });

    [TestMethod]
    public void LoadScriptModule_InsideMovedModule_IsLoadedOnceAndMoved()
    {
        var load = new LoadScriptModule { ScriptModulePath = scriptModulePath.Value };
        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(CreateLoadedModule(load, ScalarType.Float64)));
        var module = workflow.RoundTrip().Run<WorkflowModule<Tensor, Tensor>>().Single();

        Assert.AreEqual("backbone", module.named_children().Single().name);
        CollectionAssert.AreEqual(new[] { ScalarType.Float64 }, ParameterTypes(module));
        Assert.AreEqual(ScalarType.Float64, module.call(ones(3, 2, dtype: ScalarType.Float64)).dtype);

        module.to(ScalarType.Float32);
        Assert.AreEqual(1, module.named_children().Count());
        Assert.AreEqual(ScalarType.Float32, module.call(ones(3, 2)).dtype);
        Assert.AreEqual(ScalarType.Float32, module.Process(Observable.Return(ones(3, 2))).ToList().Wait().Single().dtype);
    }

    [TestMethod]
    public void LoadModuleArchitecture_InsideMovedModule_IsLoadedOnceAndMoved()
    {
        var load = new LoadModuleArchitecture { ModelArchitecture = Bonsai.ML.Torch.NeuralNets.Architecture.ModelArchitecture.Mnist };
        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(CreateLoadedModule(load, ScalarType.Float64)));
        var module = workflow.RoundTrip().Run<WorkflowModule<Tensor, Tensor>>().Single();

        Assert.AreEqual("backbone", module.named_children().Single().name);
        CollectionAssert.AreEqual(new[] { ScalarType.Float64 }, ParameterTypes(module));
    }

    [TestMethod]
    public void LoadScriptModule_OutsideModule_LoadsModuleForEachSubscription()
    {
        var load = new LoadScriptModule { ScriptModulePath = scriptModulePath.Value };
        Assert.AreNotSame(load.Process().Wait(), load.Process().Wait());
    }

    [TestMethod]
    public void ConvertScalarType_Module_ConvertsParametersAndBuffers()
    {
        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(new ConvertScalarType { Type = ScalarType.Float64 }, workflow.Add(CreateScaleModule())));
        var module = workflow.RoundTrip().Run<WorkflowModule<Tensor, Tensor>>().Single();

        Assert.AreEqual(ScalarType.Float64, module.get_parameter("scale").dtype);
        Assert.AreEqual(ScalarType.Float64, module.get_buffer("offset").dtype);
        Assert.AreEqual(ScalarType.Float64, module.call(ones(1, dtype: ScalarType.Float64)).dtype);
    }

    [TestMethod]
    public void ConvertScalarType_Tensor_ConvertsTensor()
    {
        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(new ConvertScalarType { Type = ScalarType.Float64 }, workflow.Add(new Ones { Size = [2] })));
        Assert.AreEqual(ScalarType.Float64, workflow.RoundTrip().Run<Tensor>().Single().dtype);
    }

    [TestMethod]
    public void ToDevice_Module_MovesModule()
    {
        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(new ToDevice(), workflow.Add(LinearLayer(4, 2)), MapDevice(workflow)));
        var module = workflow.RoundTrip().Run<TorchSharp.Modules.Linear>().Single();
        Assert.IsTrue(module.parameters().All(parameter => parameter.device_type == DeviceType.CPU));
        CollectionAssert.AreEqual(new long[] { 3, 2 }, module.call(ones(3, 4)).shape);
    }

    [TestMethod]
    public void ToDevice_Tensor_MovesTensor()
    {
        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(new ToDevice(), workflow.Add(new Ones { Size = [2] }), MapDevice(workflow)));
        Assert.AreEqual(DeviceType.CPU, workflow.RoundTrip().Run<Tensor>().Single().device_type);
    }

    [TestMethod]
    public void RegisterParameter_OutsideModule_CreatesParameter()
    {
        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(new RegisterParameter(), workflow.Add(new Ones { Size = [2] })));
        var parameter = workflow.Run<TorchSharp.Modules.Parameter>().Single();
        Assert.IsTrue(parameter.requires_grad);
    }

    [TestMethod]
    public void RegisterParameter_TrainedModule_Converges()
    {
        // The model is the function scale * x + offset, where both terms are parameters
        var model = new CreateModule { Name = "Affine" };
        var graph = model.Workflow;
        var scale = graph.Add(new RegisterParameter { Name = "scale" }, graph.Add(new Zeros { Size = [1] }));
        var offset = graph.Add(new RegisterParameter { Name = "offset" }, graph.Add(new Zeros { Size = [1] }));
        var input = graph.Add(new WorkflowInputBuilder());
        var scaled = graph.Add(new MultiplyBuilder(), graph.Add(new WithLatestFrom(), input, scale));
        graph.Output(graph.Add(new AddBuilder(), graph.Add(new WithLatestFrom(), scaled, offset)));

        var workflow = new ExpressionBuilderGraph();
        var module = workflow.Subject("Model", workflow.Add(model));
        workflow.Subject("Optimizer", workflow.Add(new OptimizerBuilder { OptimizerModule = new Optimizer.StochasticGradientDescent { LearningRate = 0.2 } }, module));

        var x = workflow.Add(new Reshape { Dimensions = [32, 1] }, workflow.Add(new LinSpace { Start = -1, End = 1, Count = 32 }));
        workflow.Subject("Data", workflow.Add(new LinearTarget(), x));
        var range = workflow.Add(new Bonsai.Reactive.Range { Start = 0, Count = 300 });
        var batch = Member(workflow, "Item2", workflow.Add(new WithLatestFrom(), range, workflow.Add(new SubscribeSubject { Name = "Data" })));

        var zero = workflow.Add(new ZeroGradient { Name = "Optimizer" }, batch);
        var prediction = workflow.Add(new ForwardBuilder { Name = "Model" }, Member(workflow, "Item1", zero));
        var loss = workflow.Add(new LossBuilder { LossModule = new Loss.MeanSquaredError() }, workflow.Add(new Zip(), prediction, Member(workflow, "Item2", zero)));
        var step = workflow.Add(new OptimizationStep { Name = "Optimizer" }, workflow.Add(new Backward(), loss));
        workflow.Output(workflow.Add(new WithLatestFrom(), step, workflow.Add(new SubscribeSubject { Name = "Model" })));

        var result = workflow.RoundTrip().Run<Tuple<Tensor, WorkflowModule<Tensor, Tensor>>>().Last();
        Assert.IsTrue(result.Item1.ToDouble() < 1e-3, $"The loss was {result.Item1.ToDouble()}.");
        Assert.AreEqual(2, result.Item2.get_parameter("scale").ToDouble(), 0.05);
        Assert.AreEqual(1, result.Item2.get_parameter("offset").ToDouble(), 0.05);
    }

    // An autoencoder assembled from an encoder and a decoder which are declared on their own
    static ExpressionBuilderGraph CreateAutoencoderWorkflow()
    {
        var workflow = new ExpressionBuilderGraph();
        workflow.Subject("Encoder", workflow.Add(LinearLayer(4, 2)));
        workflow.Subject("Decoder", workflow.Add(LinearLayer(2, 4)));

        var module = new CreateModule { Name = "Autoencoder" };
        var graph = module.Workflow;
        graph.Add(new RegisterModule { Name = "Encoder" }, graph.Add(new SubscribeSubject { Name = "Encoder" }));
        graph.Add(new RegisterModule { Name = "Decoder" }, graph.Add(new SubscribeSubject { Name = "Decoder" }));
        var input = graph.Add(new WorkflowInputBuilder());
        var code = graph.Add(new ForwardBuilder { Name = "Encoder" }, input);
        graph.Output(graph.Add(new ForwardBuilder { Name = "Decoder" }, code));
        workflow.Subject("Autoencoder", workflow.Add(module));
        return workflow;
    }

    [TestMethod]
    public void RegisterModule_SharedModules_BecomeNamedChildren()
    {
        var workflow = CreateAutoencoderWorkflow();
        var autoencoder = workflow.Add(new SubscribeSubject { Name = "Autoencoder" });
        var encoder = workflow.Add(new SubscribeSubject { Name = "Encoder" });
        workflow.Output(workflow.Add(new Take { Count = 1 }, workflow.Add(new Zip(), autoencoder, encoder)));

        var result = workflow.RoundTrip().Run<Tuple<WorkflowModule<Tensor, Tensor>, TorchSharp.Modules.Linear>>().Single();
        var names = result.Item1.named_parameters().Select(parameter => parameter.name).ToArray();
        CollectionAssert.AreEqual(new[] { "Encoder.weight", "Encoder.bias", "Decoder.weight", "Decoder.bias" }, names);
        Assert.AreSame(result.Item2, result.Item1.named_children().First().module);
        CollectionAssert.AreEqual(new long[] { 3, 4 }, result.Item1.call(ones(3, 4)).shape);
    }

    [TestMethod]
    public void Forward_PartOfComposedModule_ReturnsOutputOfPart()
    {
        var workflow = CreateAutoencoderWorkflow();
        var input = AddTensors(workflow, 1, 3, 4);
        var code = workflow.Add(new ForwardBuilder { Name = "Encoder" }, input);
        var decoded = workflow.Add(new ForwardBuilder { Name = "Decoder" }, code);
        var reconstruction = workflow.Add(new ForwardBuilder { Name = "Autoencoder" }, input);
        workflow.Output(workflow.Add(new Zip(), code, decoded, reconstruction));

        var result = workflow.Run<Tuple<Tensor, Tensor, Tensor>>().Single();
        CollectionAssert.AreEqual(new long[] { 3, 2 }, result.Item1.shape);
        Assert.IsTrue(result.Item2.allclose(result.Item3));
    }

    [TestMethod]
    public void CreateModule_NestedModule_RegistersChildUnderItsName()
    {
        var module = new CreateModule { Name = "Network" };
        var input = module.Workflow.Add(new WorkflowInputBuilder());
        var block = module.Workflow.Add(CreateResidualBlock(4, "Block"), input);
        module.Workflow.Output(module.Workflow.Add(LinearLayer(4, 1), block));

        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(module));
        var result = workflow.RoundTrip().Run<nn.Module<Tensor, Tensor>>().Single();
        var names = result.named_parameters().Select(parameter => parameter.name).ToArray();
        CollectionAssert.AreEqual(new[] { "Block.0.weight", "Block.0.bias", "1.weight", "1.bias" }, names);
        CollectionAssert.AreEqual(new long[] { 3, 1 }, result.call(ones(3, 4)).shape);
    }

    [TestMethod]
    public void CreateModule_ReferenceToWorkflowModule_KeepsComponentsOfEachModuleApart()
    {
        // The outer module passes the output of its own layer through a module declared outside it
        var workflow = new ExpressionBuilderGraph();
        workflow.Subject("Inner", workflow.Add(CreateResidualBlock(4)));
        var module = new CreateModule { Name = "Outer" };
        var input = module.Workflow.Add(new WorkflowInputBuilder());
        var linear = module.Workflow.Add(LinearLayer(4, 4), input);
        module.Workflow.Output(module.Workflow.Add(new ForwardBuilder { Name = "Inner" }, linear));
        workflow.Output(workflow.Add(module));

        var result = workflow.Run<WorkflowModule<Tensor, Tensor>>().Single();
        var names = result.named_parameters().Select(parameter => parameter.name).ToArray();
        CollectionAssert.AreEqual(new[] { "0.weight", "0.bias" }, names);
        CollectionAssert.AreEqual(new long[] { 3, 4 }, result.call(ones(3, 4)).shape);
    }

    [TestMethod]
    public void WorkflowModule_CallWithInvalidInput_CanBeCalledAgain()
    {
        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(CreateResidualBlock(4)));
        var module = workflow.Run<nn.Module<Tensor, Tensor>>().Single();
        Assert.ThrowsException<System.Runtime.InteropServices.ExternalException>(() => module.call(ones(3, 5)));
        CollectionAssert.AreEqual(new long[] { 3, 4 }, module.call(ones(3, 4)).shape);
        Assert.AreEqual(2, module.parameters().Count());
    }

    [TestMethod]
    public void CreateModule_MismatchedConnections_FailsToBuild()
    {
        var workflow = new ExpressionBuilderGraph();
        var range = workflow.Add(new Bonsai.Reactive.Range { Start = 0, Count = 2 });
        var module = new CreateModule();
        var first = module.Workflow.Add(new WorkflowInputBuilder<Tensor> { Index = 0 });
        var second = module.Workflow.Add(new WorkflowInputBuilder<Tensor> { Index = 1 });
        module.Workflow.Output(module.Workflow.Add(new AddBuilder(), module.Workflow.Add(new Zip(), first, second)));
        workflow.Output(workflow.Add(module, range, range));
        var exception = Assert.ThrowsException<WorkflowBuildException>(() => workflow.Build());
        StringAssert.Contains(exception.Message, "do not match the types declared");
    }
}
