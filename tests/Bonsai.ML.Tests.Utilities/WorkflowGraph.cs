using System.Reactive.Linq;
using System.Xml;
using Bonsai.Dag;
using Bonsai.Expressions;

namespace Bonsai.ML.Tests.Utilities;

using GraphNode = Node<ExpressionBuilder, ExpressionBuilderArgument>;

/// <summary>
/// Helper class to assemble Bonsai workflows in code and run them in unit tests.
/// </summary>
public static class WorkflowGraph
{
    /// <summary>
    /// Adds an element to the workflow and connects the specified nodes to it, in order.
    /// </summary>
    /// <param name="workflow">The workflow to add the element to.</param>
    /// <param name="element">The expression builder to add, or the operator to add as a combinator.</param>
    /// <param name="inputs">The nodes to connect to the inputs of the element.</param>
    /// <returns>The node which was added to the workflow.</returns>
    public static GraphNode Add(this ExpressionBuilderGraph workflow, object element, params GraphNode[] inputs)
    {
        var builder = element as ExpressionBuilder ?? new CombinatorBuilder { Combinator = element };
        var node = workflow.Add(builder);
        for (int i = 0; i < inputs.Length; i++)
        {
            workflow.AddEdge(inputs[i], node, new ExpressionBuilderArgument(i));
        }

        return node;
    }

    /// <summary>
    /// Makes the specified node the output of the workflow.
    /// </summary>
    /// <param name="workflow">The workflow to add the output to.</param>
    /// <param name="input">The node whose values are the output of the workflow.</param>
    /// <returns>The output node which was added to the workflow.</returns>
    public static GraphNode Output(this ExpressionBuilderGraph workflow, GraphNode input)
    {
        return workflow.Add(new WorkflowOutputBuilder(), input);
    }

    /// <summary>
    /// Shares the values of the specified node through a behavior subject.
    /// </summary>
    /// <param name="workflow">The workflow to add the subject to.</param>
    /// <param name="name">The name of the subject.</param>
    /// <param name="input">The node whose values are shared.</param>
    /// <returns>The subject node which was added to the workflow.</returns>
    public static GraphNode Subject(this ExpressionBuilderGraph workflow, string name, GraphNode input)
    {
        return workflow.Add(new Bonsai.Reactive.BehaviorSubject { Name = name }, input);
    }

    /// <summary>
    /// Runs the workflow until it terminates and returns the values of its output.
    /// </summary>
    /// <typeparam name="TResult">The type of the values of the output of the workflow.</typeparam>
    /// <param name="workflow">The workflow to run.</param>
    /// <returns>The values emitted by the output of the workflow.</returns>
    public static IList<TResult> Run<TResult>(this ExpressionBuilderGraph workflow)
    {
        return workflow.BuildObservable<TResult>().ToList().Wait();
    }

    /// <summary>
    /// Saves the workflow to a temporary file and loads it again, as when a workflow is opened in the editor.
    /// </summary>
    /// <param name="workflow">The workflow to save and load.</param>
    /// <returns>The workflow which was loaded from the file.</returns>
    public static ExpressionBuilderGraph RoundTrip(this ExpressionBuilderGraph workflow)
    {
        var path = Path.GetTempFileName();
        try
        {
            workflow.Save(path);
            return WorkflowHelper.LoadWorkflow(path).Workflow;
        }
        finally { File.Delete(path); }
    }

    /// <summary>
    /// Saves the workflow to the specified file path.
    /// </summary>
    /// <param name="workflow">The workflow to save.</param>
    /// <param name="path">The path of the file to write.</param>
    public static void Save(this ExpressionBuilderGraph workflow, string path)
    {
        var builder = new WorkflowBuilder(workflow);
        using (var writer = XmlWriter.Create(path, new XmlWriterSettings { Indent = true }))
        {
            WorkflowBuilder.Serializer.Serialize(writer, builder);
        }

        // The core library is written under its .NET Framework name, which Bonsai resolves on
        // every runtime. The name it has on .NET does not exist on the .NET Framework, where the
        // editor runs, so a type argument which refers to it there becomes an unknown type.
        var text = File.ReadAllText(path);
        File.WriteAllText(path, text.Replace(CoreLibrary, FrameworkCoreLibrary), System.Text.Encoding.UTF8);
    }

    const string CoreLibrary = ";assembly=System.Private.CoreLib\"";
    const string FrameworkCoreLibrary = ";assembly=mscorlib\"";
}
