using Bonsai.Expressions;
using Bonsai.ML.Tests.Utilities;
using Bonsai.ML.Torch.NeuralNets;
using static TorchSharp.torch;
using Linear = Bonsai.ML.Torch.NeuralNets.Linear.Linear;

namespace Bonsai.ML.Torch.Tests;

[TestClass]
public class ForwardTests
{
    static ExpressionBuilderGraph CreateWorkflow(object input)
    {
        var workflow = new ExpressionBuilderGraph();
        var linear = workflow.Add(new LinearModuleBuilder { LinearModule = new Linear { InputSize = 4, OutputSize = 2 } });
        workflow.Subject("Model", linear);
        var source = workflow.Add(input);
        var forward = workflow.Add(new ForwardBuilder { Name = "Model" }, source);
        workflow.Output(forward);
        return workflow;
    }

    [TestMethod]
    public void NamedModule_TensorInput_ReturnsModuleOutput()
    {
        var workflow = CreateWorkflow(new Ones { Size = [3, 4] });
        var result = workflow.Run<Tensor>();
        Assert.AreEqual(1, result.Count);
        CollectionAssert.AreEqual(new long[] { 3, 2 }, result[0].shape);
    }

    [TestMethod]
    public void NamedModule_AfterRoundTrip_ReturnsModuleOutput()
    {
        var workflow = CreateWorkflow(new Ones { Size = [3, 4] }).RoundTrip();
        var result = workflow.Run<Tensor>();
        CollectionAssert.AreEqual(new long[] { 3, 2 }, result[0].shape);
    }

    [TestMethod]
    public void NamedModule_MismatchedInput_FailsToBuild()
    {
        var workflow = CreateWorkflow(new IntProperty { Value = 1 });
        var exception = Assert.ThrowsException<WorkflowBuildException>(() => workflow.Build());
        StringAssert.Contains(exception.Message, "'Model' (Linear)");
        StringAssert.Contains(exception.Message, "(Tensor)");
    }
}
