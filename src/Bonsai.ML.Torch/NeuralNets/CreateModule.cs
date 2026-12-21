using System;
using System.Linq;
using System.Linq.Expressions;
using System.Collections.Generic;
using System.ComponentModel;
using System.Xml.Serialization;
using System.Reactive.Linq;
using Bonsai.Dag;
using Bonsai.Expressions;
using static TorchSharp.torch;

namespace Bonsai.ML.Torch.NeuralNets;

/// <summary>
/// Represents an operator that creates a module whose forward computation is specified by the
/// encapsulated workflow.
/// </summary>
/// <remarks>
/// <para>
/// Each WorkflowInput of the encapsulated workflow receives one input of the module and the
/// WorkflowOutput is the result of the module. The inputs and the result can be of any type. An
/// input has the type declared by its WorkflowInput. An input with no declared type has the type
/// of the sequence connected to it, or is a tensor if the operator has no connections. Freezing
/// the input types declares every input with the type it currently has, so that the sequences
/// connected to the operator can be removed without changing the types of the inputs.
/// </para>
/// <para>
/// Every module created inside the workflow becomes a child of the new module, so its parameters
/// are trained, saved and moved together with it. A child which is itself created by this operator
/// is registered under its name. Parameters, buffers and modules created elsewhere are added to
/// the module with the <see cref="RegisterParameter"/>, <see cref="RegisterBuffer"/> and
/// <see cref="RegisterModule"/> operators.
/// </para>
/// <para>
/// The workflow is subscribed to when the module is created, and again each time the module is applied to a sequence or moved to another device or data type. The modules, parameters and buffers created by the first subscription are the components of the module, and every later subscription is given those same components. A module, parameter or buffer which the workflow first creates later, such as one created for each input, does not belong to the module.
/// </para>
/// <para>
/// A <see cref="SetModuleAttributes"/> operator inside the workflow moves the module to a device and data type when the module is created, and emits the device and data type of the module for the operators inside the workflow which need them. Externalizing the properties of that operator makes them properties of this operator.
/// </para>
/// <para>
/// With no input, the operator emits the module. With one sequence the module accepts connected
/// to each WorkflowInput, the operator creates the module once for each subscription and applies
/// the workflow to the sequences, which places no constraint on when the workflow responds. With
/// an input which is a module taking and returning a single tensor, the operator composes both
/// into a sequential module. Any other input creates a new module for each of its elements.
/// </para>
/// <para>
/// Calling the module directly requires the workflow to emit the result of each call before the
/// notification of its inputs returns.
/// </para>
/// </remarks>
/// <remarks>
/// Initializes a new instance of the <see cref="CreateModule"/> class with the specified
/// expression builder workflow.
/// </remarks>
/// <param name="workflow">The expression builder workflow specifying the forward computation of the module.</param>
[WorkflowElementCategory(ElementCategory.Combinator)]
[Description("Creates a module whose forward computation is specified by the encapsulated workflow.")]
public class CreateModule(ExpressionBuilderGraph workflow) : WorkflowExpressionBuilder(workflow)
{
    static readonly Type[] moduleTypes =
    [
        typeof(WorkflowModule<,>),
        typeof(WorkflowModule<,,>),
        typeof(WorkflowModule<,,,>),
        typeof(WorkflowModule<,,,,>),
        typeof(WorkflowModule<,,,,,>),
        typeof(WorkflowModule<,,,,,,>)
    ];

    // The types the inputs of the module had the last time the workflow was built
    Type[] inferredTypes;

    /// <summary>
    /// Initializes a new instance of the <see cref="CreateModule"/> class.
    /// </summary>
    public CreateModule()
        : this(new ExpressionBuilderGraph())
    {
    }

    /// <summary>
    /// Gets or sets a value specifying whether the types of the inputs of the module are declared
    /// by the encapsulated workflow, instead of being taken from the sequences connected to the
    /// operator.
    /// </summary>
    /// <remarks>
    /// Freezing the input types replaces every WorkflowInput of the encapsulated workflow which has
    /// no declared type with one declaring the type the input had when the workflow was last built.
    /// </remarks>
    [XmlIgnore]
    [Category("Design")]
    [Externalizable(false)]
    [Description("Specifies whether the types of the inputs of the module are kept when the sequences connected to the operator are removed.")]
    public bool FreezeInputTypes
    {
        get
        {
            var inputs = GetInputs();
            return inputs.Length > 0 && inputs.All(input => GetDeclaredType(input) is not null);
        }
        set
        {
            foreach (var node in Workflow.Where(node => Unwrap(node.Value) is WorkflowInputBuilder).ToArray())
            {
                var input = (WorkflowInputBuilder)Unwrap(node.Value);
                var declaredType = GetDeclaredType(input);
                if (value && declaredType is null)
                {
                    if (inferredTypes is null || input.Index >= inferredTypes.Length)
                    {
                        throw new InvalidOperationException(
                            "The types of the inputs of the module are not known until the workflow has been built.");
                    }

                    var inputType = typeof(WorkflowInputBuilder<>).MakeGenericType(inferredTypes[input.Index]);
                    ReplaceInput(node, (WorkflowInputBuilder)Activator.CreateInstance(inputType));
                }
                else if (!value && declaredType is not null)
                {
                    ReplaceInput(node, new WorkflowInputBuilder());
                }
            }
        }
    }

    /// <inheritdoc/>
    public override Range<int> ArgumentRange => Range.Create(lowerBound: 0, upperBound: Math.Max(1, GetInputs().Length));

    WorkflowInputBuilder[] GetInputs()
    {
        return Workflow
            .Select(node => Unwrap(node.Value))
            .OfType<WorkflowInputBuilder>()
            .OrderBy(input => input.Index)
            .ToArray();
    }

    // The new input takes the position and the connections of the input it replaces
    void ReplaceInput(Node<ExpressionBuilder, ExpressionBuilderArgument> node, WorkflowInputBuilder input)
    {
        var current = (WorkflowInputBuilder)Unwrap(node.Value);
        input.Index = current.Index;
        input.Name = current.Name;

        var value = node.Value is InspectBuilder ? new InspectBuilder(input) : (ExpressionBuilder)input;
        var replacement = Workflow.Insert(Workflow.IndexOf(node), value);
        foreach (var successor in node.Successors)
        {
            Workflow.AddEdge(replacement, successor.Target, successor.Label);
        }

        Workflow.Remove(node);
    }

    static Type GetDeclaredType(WorkflowInputBuilder input)
    {
        for (var type = input.GetType(); type is not null; type = type.BaseType)
        {
            if (type.IsGenericType && type.GetGenericTypeDefinition() == typeof(WorkflowInputBuilder<>))
                return type.GetGenericArguments()[0];
        }

        return null;
    }

    /// <inheritdoc/>
    public override Expression Build(IEnumerable<Expression> arguments)
    {
        var inputs = GetInputs();
        var outputCount = Workflow.Count(node => Unwrap(node.Value) is WorkflowOutputBuilder);
        if (inputs.Length == 0 || inputs.Length > moduleTypes.Length || outputCount != 1)
        {
            throw new InvalidOperationException(
                $"The workflow of the module requires one WorkflowInput for each input of the module, up to {moduleTypes.Length}, and one WorkflowOutput, which is the result of the module.");
        }

        var sources = arguments.ToArray();
        if (sources.Length > 1 && sources.Length != inputs.Length)
        {
            throw new InvalidOperationException(
                "The operator requires either no connections, a single connection, or one connection for each WorkflowInput of the module.");
        }

        // An input with no declared type takes the type of the sequence connected to it
        var inputTypes = new Type[inputs.Length];
        for (int i = 0; i < inputs.Length; i++)
        {
            inputTypes[i] = GetDeclaredType(inputs[i]);
            if (inputTypes[i] is null && sources.Length == inputs.Length)
            {
                var sourceType = sources[i].Type.GetGenericArguments()[0];
                if (!typeof(nn.Module).IsAssignableFrom(sourceType))
                    inputTypes[i] = sourceType;
            }

            inputTypes[i] ??= typeof(Tensor);
        }

        inferredTypes = inputTypes;

        var parameters = inputTypes
            .Select((type, i) => Expression.Parameter(typeof(IObservable<>).MakeGenericType(type), $"input{i + 1}"))
            .ToArray();
        return BuildWorkflow(parameters, null, selectorBody =>
        {
            var selector = Expression.Lambda(selectorBody, parameters);
            var resultType = selectorBody.Type.GetGenericArguments()[0];
            var moduleType = moduleTypes[inputs.Length - 1].MakeGenericType([.. inputTypes, resultType]);
            var name = Expression.Property(Expression.Constant(this), nameof(Name));
            var factory = Expression.Lambda(Expression.New(moduleType.GetConstructors().Single(), name, selector));
            var create = Expression.Call(typeof(CreateModule), nameof(Create), [moduleType], factory);
            if (sources.Length == 0)
                return ModuleDispatch.BuildCreate(create, name);

            if (sources.Length > 1)
            {
                return ModuleDispatch.BuildInputs(create, sources, name) ?? throw new InvalidOperationException(
                    "The sequences connected to the operator do not match the types declared by the WorkflowInput nodes of the module.");
            }

            var dispatch = ModuleDispatch.BuildInput(create, sources[0], name);
            if (dispatch is not null)
                return dispatch;

            var sourceType = sources[0].Type.GetGenericArguments()[0];
            return Expression.Call(typeof(CreateModule), nameof(Trigger), [sourceType, moduleType], sources[0], create);
        });
    }

    static IObservable<TModule> Create<TModule>(Func<TModule> factory)
    {
        return Observable.Defer(() => Observable.Return(factory()));
    }

    static IObservable<TModule> Trigger<TSource, TModule>(IObservable<TSource> source, IObservable<TModule> create)
    {
        return source.SelectMany(_ => create.Take(1));
    }
}
