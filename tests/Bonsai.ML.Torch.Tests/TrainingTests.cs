using Bonsai.Dag;
using Bonsai.Expressions;
using Bonsai.ML.Tests.Utilities;
using Bonsai.ML.Torch.NeuralNets;
using Bonsai.Reactive;
using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using Linear = Bonsai.ML.Torch.NeuralNets.Linear.Linear;
using Loss = Bonsai.ML.Torch.NeuralNets.Loss;
using Optimizer = Bonsai.ML.Torch.NeuralNets.Optimizer;
using Scheduler = Bonsai.ML.Torch.NeuralNets.LearningRateScheduler;
using Activation = Bonsai.ML.Torch.NeuralNets.ActivationFunction;

namespace Bonsai.ML.Torch.Tests;

using GraphNode = Node<ExpressionBuilder, ExpressionBuilderArgument>;

[TestClass]
public class TrainingTests
{
    static GraphNode Member(ExpressionBuilderGraph workflow, string selector, GraphNode input)
    {
        return workflow.Add(new MemberSelectorBuilder { Selector = selector }, input);
    }

    // Declares the model, the optimizer and the data, and returns a sequence of batches
    static GraphNode AddTrainingSetup(ExpressionBuilderGraph workflow, object optimizer, int steps, object model = null)
    {
        model ??= new LinearModuleBuilder { LinearModule = new Linear { InputSize = 1, OutputSize = 1 } };
        var module = workflow.Subject("Model", workflow.Add(model));
        workflow.Subject("Optimizer", workflow.Add(new OptimizerBuilder { OptimizerModule = optimizer }, module));

        var x = workflow.Add(new LinSpace { Start = -1, End = 1, Count = 32 });
        var reshaped = workflow.Add(new Reshape { Dimensions = [32, 1] }, x);
        workflow.Subject("Data", workflow.Add(new LinearTarget(), reshaped));

        var range = workflow.Add(new Bonsai.Reactive.Range { Start = 0, Count = steps });
        var data = workflow.Add(new SubscribeSubject { Name = "Data" });
        var latest = workflow.Add(new WithLatestFrom(), range, data);
        return Member(workflow, "Item2", latest);
    }

    // Clears the gradients, runs the model on the batch and computes the gradients of the loss
    static GraphNode AddForwardBackward(ExpressionBuilderGraph workflow, GraphNode batch)
    {
        var zero = workflow.Add(new ZeroGradient { Name = "Optimizer" }, batch);
        var prediction = workflow.Add(new ForwardBuilder { Name = "Model" }, Member(workflow, "Item1", zero));
        var target = Member(workflow, "Item2", zero);
        var loss = workflow.Add(new LossBuilder { LossModule = new Loss.MeanSquaredError() }, workflow.Add(new Zip(), prediction, target));
        return workflow.Add(new Backward(), loss);
    }

    static void AssertConverged(IList<Tensor> losses, double tolerance = 1e-3)
    {
        var first = losses.First().ToDouble();
        var last = losses.Last().ToDouble();
        Assert.IsTrue(last < tolerance, $"The loss went from {first} to {last}.");
    }

    [TestMethod]
    public void NamedOperators_FlatTrainingStep_Converges()
    {
        var workflow = new ExpressionBuilderGraph();
        var batch = AddTrainingSetup(workflow, new Optimizer.StochasticGradientDescent { LearningRate = 0.2 }, steps: 300);
        var loss = AddForwardBackward(workflow, batch);
        workflow.Output(workflow.Add(new OptimizationStep { Name = "Optimizer" }, loss));
        AssertConverged(workflow.Run<Tensor>());
    }

    [TestMethod]
    public void NamedOperators_AfterRoundTrip_Converges()
    {
        var workflow = new ExpressionBuilderGraph();
        var batch = AddTrainingSetup(workflow, new Optimizer.StochasticGradientDescent { LearningRate = 0.2 }, steps: 300);
        var loss = AddForwardBackward(workflow, batch);
        workflow.Output(workflow.Add(new OptimizationStep { Name = "Optimizer" }, loss));
        AssertConverged(workflow.RoundTrip().Run<Tensor>());
    }

    [TestMethod]
    public void OptimizationStep_ClosureWithLbfgs_Converges()
    {
        var workflow = new ExpressionBuilderGraph();
        var batch = AddTrainingSetup(workflow, new Optimizer.Lbfgs { LearningRate = 1 }, steps: 5);

        var closure = new CreateObservable();
        var input = closure.Workflow.Add(new WorkflowInputBuilder());
        closure.Workflow.Output(AddForwardBackward(closure.Workflow, input));

        var step = workflow.Add(new OptimizationStep { Name = "Optimizer" }, workflow.Add(closure, batch));
        workflow.Output(step);
        AssertConverged(workflow.RoundTrip().Run<Tensor>(), tolerance: 1e-6);
    }

    [TestMethod]
    public void OptimizationStep_NamedModule_FailsToBuild()
    {
        var workflow = new ExpressionBuilderGraph();
        var batch = AddTrainingSetup(workflow, new Optimizer.StochasticGradientDescent { LearningRate = 0.2 }, steps: 1);
        workflow.Output(workflow.Add(new OptimizationStep { Name = "Model" }, batch));
        var exception = Assert.ThrowsException<WorkflowBuildException>(() => workflow.Build());
        StringAssert.Contains(exception.Message, "not a Optimizer");
    }

    [TestMethod]
    public void SchedulerStep_NamedScheduler_ReducesLearningRate()
    {
        var workflow = new ExpressionBuilderGraph();
        var batch = AddTrainingSetup(workflow, new Optimizer.StochasticGradientDescent { LearningRate = 0.2 }, steps: 3);
        var optimizer = workflow.Add(new SubscribeSubject { Name = "Optimizer" });
        var scheduler = workflow.Add(new LearningRateSchedulerBuilder { LearningRateScheduler = new Scheduler.Step { StepSize = 1, Gamma = 0.5 } }, optimizer);
        workflow.Subject("Scheduler", scheduler);

        var loss = AddForwardBackward(workflow, batch);
        var step = workflow.Add(new OptimizationStep { Name = "Optimizer" }, loss);
        var schedule = workflow.Add(new SchedulerStep { Name = "Scheduler" }, step);
        var training = workflow.Add(new SetTrainingMode { Name = "Model", Mode = TrainingMode.Evaluation }, schedule);
        var latest = workflow.Add(new WithLatestFrom(), training, workflow.Add(new SubscribeSubject { Name = "Optimizer" }));
        workflow.Output(Member(workflow, "Item2", latest));

        var result = workflow.Run<optim.Optimizer>().Last();
        Assert.AreEqual(0.2 * 0.125, result.ParamGroups.First().LearningRate, 1e-9);
    }

    [TestMethod]
    public void ModuleOperator_ModuleInput_ComposesSequential()
    {
        var workflow = new ExpressionBuilderGraph();
        var first = workflow.Add(new LinearModuleBuilder { LinearModule = new Linear { InputSize = 4, OutputSize = 8 } });
        var activation = workflow.Add(new ActivationFunctionBuilder { ActivationFunction = new Activation.Relu() }, first);
        var second = workflow.Add(new LinearModuleBuilder { LinearModule = new Linear { InputSize = 8, OutputSize = 2 } }, activation);
        workflow.Output(second);

        var module = workflow.RoundTrip().Run<Sequential>().Single();
        Assert.AreEqual(3, module.children().Count());
        CollectionAssert.AreEqual(new long[] { 5, 2 }, module.call(ones(5, 4)).shape);
    }

    [TestMethod]
    public void ModuleOperator_TensorInput_AppliesModule()
    {
        var workflow = new ExpressionBuilderGraph();
        var input = workflow.Add(new LinSpace { Start = -1, End = 1, Count = 5 });
        workflow.Output(workflow.Add(new ActivationFunctionBuilder { ActivationFunction = new Activation.Relu() }, input));
        var result = workflow.Run<Tensor>().Single();
        CollectionAssert.AreEqual(new float[] { 0, 0, 0, 0.5f, 1 }, result.data<float>().ToArray());
    }

    [TestMethod]
    public void ModuleOperator_OtherInput_CreatesModuleForEachElement()
    {
        var workflow = new ExpressionBuilderGraph();
        var trigger = workflow.Add(new Bonsai.Reactive.Range { Start = 0, Count = 2 });
        workflow.Output(workflow.Add(new LinearModuleBuilder { LinearModule = new Linear { InputSize = 4, OutputSize = 8 } }, trigger));
        var result = workflow.Run<TorchSharp.Modules.Linear>();
        Assert.AreEqual(2, result.Count);
        Assert.AreNotSame(result[0], result[1]);
    }

    // A residual block: the output is the input plus a linear layer followed by an activation
    static CreateModule CreateResidualBlock(long size)
    {
        var module = new CreateModule { Name = "Residual" };
        var input = module.Workflow.Add(new WorkflowInputBuilder());
        var linear = module.Workflow.Add(new LinearModuleBuilder { LinearModule = new Linear { InputSize = size, OutputSize = size } }, input);
        var activation = module.Workflow.Add(new ActivationFunctionBuilder { ActivationFunction = new Activation.Tanh() }, linear);
        var sum = module.Workflow.Add(new AddBuilder(), module.Workflow.Add(new Zip(), input, activation));
        module.Workflow.Output(sum);
        return module;
    }

    [TestMethod]
    public void CreateModule_ResidualBlock_RegistersChildModules()
    {
        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(CreateResidualBlock(4)));
        var module = workflow.RoundTrip().Run<nn.Module<Tensor, Tensor>>().Single();

        var names = module.named_parameters().Select(parameter => parameter.name).ToArray();
        CollectionAssert.AreEqual(new[] { "0.weight", "0.bias" }, names);
        Assert.AreEqual(2, module.children().Count());

        var input = ones(3, 4);
        var expected = input + module.children().First().parameters().First().mm(input.T).T.add(module.children().First().parameters().Last()).tanh();
        Assert.IsTrue(module.call(input).allclose(expected));
    }

    [TestMethod]
    public void CreateModule_TensorInput_AppliesModule()
    {
        var workflow = new ExpressionBuilderGraph();
        var input = workflow.Add(new Ones { Size = [3, 4] });
        workflow.Output(workflow.Add(CreateResidualBlock(4), input));
        var result = workflow.Run<Tensor>().Single();
        CollectionAssert.AreEqual(new long[] { 3, 4 }, result.shape);
    }

    [TestMethod]
    public void CreateModule_EmptyWorkflow_FailsToBuild()
    {
        var workflow = new ExpressionBuilderGraph();
        workflow.Output(workflow.Add(new CreateModule()));
        var exception = Assert.ThrowsException<WorkflowBuildException>(() => workflow.Build());
        StringAssert.Contains(exception.Message, "requires one WorkflowInput");
    }
}
