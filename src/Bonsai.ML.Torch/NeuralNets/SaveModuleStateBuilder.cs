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
/// Represents an operator that saves a module's state to a file.
/// </summary>
[Description("Saves a module's state to a file.")]
[WorkflowElementCategory(ElementCategory.Sink)]
public class SaveModuleStateBuilder : SingleArgumentExpressionBuilder
{
    /// <summary>
    /// The path where the module's state will be stored.
    /// </summary>
    [Description("The path where the module's state will be stored.")]
    [Editor("Bonsai.Design.SaveFileNameEditor, Bonsai.Design", DesignTypes.UITypeEditor)]
    public string ModulePath { get; set; }

    /// <inheritdoc/>
    public override Expression Build(IEnumerable<Expression> arguments)
    {
        var source = arguments.First();
        var moduleType = source.Type.GetGenericArguments()[0];
        if (!typeof(nn.Module).IsAssignableFrom(moduleType))
            throw new InvalidOperationException("The SaveModuleState operator requires a torch module as input.");

        return Expression.Call(Expression.Constant(this), nameof(Process), [moduleType], source);
    }

    private IObservable<TModule> Process<TModule>(IObservable<TModule> source) where TModule : nn.Module
    {
        return source.Select(module =>
        {
            module.save(ModulePath);
            return module;
        });
    }
}
