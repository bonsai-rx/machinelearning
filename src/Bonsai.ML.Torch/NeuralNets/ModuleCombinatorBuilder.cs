using Bonsai.Expressions;
using System;
using System.ComponentModel;
using System.Linq;
using System.Linq.Expressions;
using System.Collections.Generic;
using System.Reflection;

namespace Bonsai.ML.Torch.NeuralNets;

/// <summary>
/// Represents a base class for module combinator builders.
/// </summary>
public abstract class ModuleCombinatorBuilder : ExpressionBuilder, ICustomTypeDescriptor, INamedElement
{
    /// <inheritdoc/>
    string INamedElement.Name => $"{BuilderName}.{GetElementDisplayName(Module)}";

    internal abstract string BuilderName { get; }

    internal object Module { get; set; }

    /// <inheritdoc/>
    public override Range<int> ArgumentRange => Range.Create(0, 1);

    /// <inheritdoc/>
    /// <remarks>
    /// With no input, the operator emits the module. With an input the module accepts, the operator
    /// creates the module once for each subscription and passes every input through it. With an input
    /// which is a module taking and returning a single tensor, the operator composes both into a
    /// sequential module. Any other input creates a new module for each of its elements.
    /// </remarks>
    public override Expression Build(IEnumerable<Expression> arguments)
    {
        var moduleFactory = Module.GetType();
        var instance = Expression.Constant(Module, moduleFactory);
        var methods = moduleFactory.GetMethods(BindingFlags.Public | BindingFlags.Instance).Where(m => m.Name == "Process").ToArray();
        var createMethod = methods.FirstOrDefault(m => !m.IsGenericMethod && m.GetParameters().Length == 0);
        var create = createMethod is null ? null : Expression.Call(instance, createMethod);

        var argument = arguments.FirstOrDefault();
        if (argument is null)
        {
            if (create is null)
                throw new InvalidOperationException($"The {GetElementDisplayName(Module)} operator requires an input.");

            return ModuleDispatch.BuildCreate(create);
        }

        if (create is not null)
        {
            var dispatch = ModuleDispatch.BuildInput(create, argument);
            if (dispatch is not null)
                return dispatch;
        }

        // An operator which declares the type of its input is given the input as it is
        var typedMethod = methods.FirstOrDefault(m =>
            !m.IsGenericMethod &&
            m.GetParameters().Length == 1 &&
            m.GetParameters()[0].ParameterType.IsAssignableFrom(argument.Type));
        if (typedMethod is not null)
            return Expression.Call(instance, typedMethod, argument);

        var argumentType = argument.Type.GetGenericArguments()[0];
        var methodInfo = methods.First(m => m.IsGenericMethodDefinition && m.GetGenericArguments().Length == 1);

        // An operator which takes a collection of parameters also accepts the module they belong to
        var constraints = methodInfo.GetGenericArguments()[0].GetGenericParameterConstraints();
        if (constraints.Contains(typeof(IEnumerable<TorchSharp.Modules.Parameter>)) &&
            typeof(TorchSharp.torch.nn.Module).IsAssignableFrom(argumentType))
        {
            argument = Expression.Call(typeof(ModuleDispatch), nameof(ModuleDispatch.Parameters), [argumentType], argument);
            argumentType = typeof(IEnumerable<TorchSharp.Modules.Parameter>);
        }

        return Expression.Call(instance, methodInfo.MakeGenericMethod(argumentType), argument);
    }

    AttributeCollection ICustomTypeDescriptor.GetAttributes()
    {
        var attributes = TypeDescriptor.GetAttributes(GetType());
        var defaultProperty = TypeDescriptor.GetDefaultProperty(GetType());
        if (defaultProperty != null)
        {
            var instance = defaultProperty.GetValue(this);
            var instanceAttributes = TypeDescriptor.GetAttributes(instance);
            if (instanceAttributes[typeof(DescriptionAttribute)] is DescriptionAttribute description)
            {
                return AttributeCollection.FromExisting(attributes, description);
            }
        }

        return attributes;
    }

    string ICustomTypeDescriptor.GetClassName()
    {
        return TypeDescriptor.GetClassName(GetType());
    }

    string ICustomTypeDescriptor.GetComponentName()
    {
        return null;
    }

    TypeConverter ICustomTypeDescriptor.GetConverter()
    {
        return TypeDescriptor.GetConverter(GetType());
    }

    EventDescriptor ICustomTypeDescriptor.GetDefaultEvent()
    {
        return null;
    }

    PropertyDescriptor ICustomTypeDescriptor.GetDefaultProperty()
    {
        var defaultProperty = TypeDescriptor.GetDefaultProperty(GetType());
        return defaultProperty != null ? new ModuleCombinatorPropertyDescriptor(defaultProperty) : null;
    }

    object ICustomTypeDescriptor.GetEditor(Type editorBaseType)
    {
        return TypeDescriptor.GetEditor(GetType(), editorBaseType);
    }

    EventDescriptorCollection ICustomTypeDescriptor.GetEvents()
    {
        return EventDescriptorCollection.Empty;
    }

    EventDescriptorCollection ICustomTypeDescriptor.GetEvents(Attribute[] attributes)
    {
        return EventDescriptorCollection.Empty;
    }

    PropertyDescriptorCollection ICustomTypeDescriptor.GetProperties()
    {
        return ((ICustomTypeDescriptor)this).GetProperties([]);
    }

    PropertyDescriptorCollection ICustomTypeDescriptor.GetProperties(Attribute[] attributes)
    {
        var baseProperties = TypeDescriptor.GetProperties(GetType(), attributes);
        var defaultProperty = TypeDescriptor.GetDefaultProperty(GetType());
        if (defaultProperty != null)
        {
            var instance = defaultProperty.GetValue(this);
            var instanceProperties = TypeDescriptor.GetProperties(instance, attributes);
            var properties = new PropertyDescriptor[baseProperties.Count + instanceProperties.Count];
            for (int i = 0; i < baseProperties.Count; i++)
            {
                var baseProperty = baseProperties[i];
                if (baseProperty == defaultProperty)
                {
                    baseProperty = new ModuleCombinatorPropertyDescriptor(defaultProperty);
                }

                properties[i] = baseProperty;
            }

            for (int i = 0; i < instanceProperties.Count; i++)
            {
                var expandedProperty = instanceProperties[i];
                properties[i + baseProperties.Count] = expandedProperty;
            }
            return new PropertyDescriptorCollection(properties);
        }

        return baseProperties;
    }

    object ICustomTypeDescriptor.GetPropertyOwner(PropertyDescriptor pd)
    {
        return pd?.ComponentType.IsAssignableFrom(GetType()) == true ? this : Module;
    }
}
