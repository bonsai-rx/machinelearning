using Bonsai.ML.Tests.Utilities;
using TorchSharp;
using static TorchSharp.torch;

namespace Bonsai.ML.Pca.Torch.Tests;

/// <summary>
/// Tests for the operators of the package, which run in the OperatorTests workflow.
/// </summary>
/// <remarks>
/// The workflow reads the data from a file, runs it through one pipeline for each test and saves the results, which the tests compare with the results of calling the models directly.
/// </remarks>
[TestClass]
public class OperatorTests
{
    private const int Batches = 5;
    private static readonly string BasePath = AppDomain.CurrentDomain.BaseDirectory;
    private static Tensor data = empty(0);

    private static Tensor Load(string fileName)
    {
        return Tensor.Load(Path.Combine(BasePath, fileName));
    }

    /// <summary>
    /// Saves the data and runs the workflow.
    /// </summary>
    [ClassInitialize]
    public static async Task RunWorkflow(TestContext context)
    {
        manual_seed(0);
        var scale = tensor(new[] { 3f, 2f, 1f, 0.5f });
        var offset = tensor(new[] { 1f, -2f, 0.5f, 4f });
        data = randn(200, 4) * scale + offset;
        data.Save(Path.Combine(BasePath, "data.pt"));

        var currentDirectory = Environment.CurrentDirectory;
        Environment.CurrentDirectory = BasePath;
        try
        {
            await WorkflowHelper.RunWorkflow(Path.Combine(BasePath, "OperatorTests.bonsai"));
        }
        finally { Environment.CurrentDirectory = currentDirectory; }
    }

    /// <summary>
    /// Deletes the files written for the tests.
    /// </summary>
    [ClassCleanup]
    public static void DeleteFiles()
    {
        foreach (var file in Directory.GetFiles(BasePath, "*.pt"))
        {
            File.Delete(file);
        }
    }

    [TestMethod]
    public void TestPca()
    {
        using var model = new Pca { NumComponents = 3 };
        model.Fit(data);
        var transformed = model.Transform(data);

        Assert.IsTrue(allclose(transformed, Load("pca_transformed.pt")));
        Assert.IsTrue(allclose(model.Reconstruct(transformed), Load("pca_reconstructed.pt")));
    }

    [TestMethod]
    public void TestProbabilisticPca()
    {
        using var model = new ProbabilisticPca
        {
            InitialVariance = 0.5,
            Iterations = 50,
            Generator = new Generator(1)
        };
        model.Fit(data);
        var transformed = model.Transform(data);

        Assert.IsTrue(allclose(transformed, Load("ppca_transformed.pt")));
        Assert.IsTrue(allclose(model.Reconstruct(transformed), Load("ppca_reconstructed.pt")));
    }

    [TestMethod]
    public void TestOnlinePcaGha()
    {
        using var model = new OnlinePcaGha { LearningRate = 0.05, Generator = new Generator(2) };
        var transformed = empty(0);
        for (int i = 0; i < Batches; i++)
        {
            transformed = model.FitAndTransform(data);
        }

        Assert.IsTrue(allclose(model.Reconstruct(transformed), Load("gha_reconstructed.pt")));
    }

    [TestMethod]
    public void TestOnlineProbabilisticPca()
    {
        using var model = new OnlineProbabilisticPca
        {
            Rho = 0.2,
            ReorthogonalizePeriod = 2,
            Generator = new Generator(3)
        };
        for (int i = 0; i < Batches; i++)
        {
            model.Fit(data);
        }

        Assert.IsTrue(allclose(model.Transform(data), Load("oppca_transformed.pt")));
    }

    [TestMethod]
    public void TestResubscriptionStartsFromUnfittedModel()
    {
        using var model = new OnlinePcaGha { LearningRate = 0.05, Generator = new Generator(4) };
        var transformed = model.FitAndTransform(data);

        Assert.IsTrue(allclose(transformed, Load("resubscribed_transformed.pt")));
    }
}
