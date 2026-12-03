using System;
using System.Linq;
using System.Linq.Expressions;
using System.Collections.Generic;
using System.ComponentModel;
using System.Reactive.Linq;
using static TorchSharp.torch;
using Bonsai.Expressions;

namespace Bonsai.ML.Torch.NeuralNets;

/// <summary>
/// Represents an operator that loads a module's state from a file.
/// </summary>
[Description("Loads a module's state from a file.")]
[WorkflowElementCategory(ElementCategory.Sink)]
public class LoadModuleStateBuilder : SingleArgumentExpressionBuilder
{
    /// <summary>
    /// The path to the module's saved state.
    /// </summary>
    [Description("The path to the module's saved state.")]
    [Editor("Bonsai.Design.OpenFileNameEditor, Bonsai.Design", DesignTypes.UITypeEditor)]
    public string ModulePath { get; set; }

    /// <inheritdoc/>
    public override Expression Build(IEnumerable<Expression> arguments)
    {
        var source = arguments.First();
        var moduleType = source.Type.GetGenericArguments()[0];
        if (!typeof(nn.Module).IsAssignableFrom(moduleType))
            throw new InvalidOperationException("The LoadModuleState operator requires a torch module as input.");

        return Expression.Call(Expression.Constant(this), nameof(Process), [moduleType], source);
    }

    private IObservable<TModule> Process<TModule>(IObservable<TModule> source) where TModule : nn.Module
    {
        return source.Select(module =>
        {
            module.load(ModulePath);
            return module;
        });
    }
}
