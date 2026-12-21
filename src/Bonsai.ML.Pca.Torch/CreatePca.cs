using System;
using System.ComponentModel;
using System.Collections.Generic;
using System.Linq;
using System.Linq.Expressions;
using System.Reactive.Linq;
using System.Reflection;
using System.Xml.Serialization;
using Bonsai.Expressions;

namespace Bonsai.ML.Pca.Torch;

/// <summary>
/// Represents an operator that creates a PCA model.
/// </summary>
/// <remarks>
/// The type of the output sequence is the class of the selected model, so the members available downstream change with <see cref="ModelType"/>.
/// Each subscription receives its own unfitted model, which is disposed when the subscription ends.
/// To share one model between several branches of a workflow, send it through a subject.
/// </remarks>
[XmlInclude(typeof(Pca))]
[XmlInclude(typeof(ProbabilisticPca))]
[XmlInclude(typeof(OnlineProbabilisticPca))]
[XmlInclude(typeof(OnlinePcaGha))]
[WorkflowElementCategory(ElementCategory.Source)]
[Description("Creates a PCA model.")]
public class CreatePca : ZeroArgumentExpressionBuilder, INamedElement, ICustomTypeDescriptor
{
    string INamedElement.Name => $"CreatePca.{ModelType}";

    /// <summary>
    /// Gets or sets the model whose configuration is used to create each PCA model.
    /// </summary>
    [Browsable(false)]
    public PcaBaseModel Model { get; set; } = new Pca();

    /// <summary>
    /// Gets or sets the type of PCA model to create.
    /// </summary>
    [XmlIgnore]
    [RefreshProperties(RefreshProperties.All)]
    [Description("The type of PCA model to create.")]
    [Category("Combinator")]
    public PcaModelType ModelType
    {
        get => Model switch
        {
            ProbabilisticPca => PcaModelType.ProbabilisticPca,
            OnlineProbabilisticPca => PcaModelType.OnlineProbabilisticPca,
            OnlinePcaGha => PcaModelType.OnlinePcaGha,
            _ => PcaModelType.Pca,
        };
        set
        {
            if (value == ModelType) return;
            Model = value switch
            {
                PcaModelType.ProbabilisticPca => new ProbabilisticPca(),
                PcaModelType.OnlineProbabilisticPca => new OnlineProbabilisticPca(),
                PcaModelType.OnlinePcaGha => new OnlinePcaGha(),
                _ => new Pca(),
            };
        }
    }

    /// <inheritdoc/>
    public override Expression Build(IEnumerable<Expression> arguments)
    {
        var processMethod = typeof(CreatePca).GetMethod(
            nameof(Process),
            BindingFlags.Static | BindingFlags.NonPublic);

        var modelType = Model.GetType();
        var genericMethod = processMethod.MakeGenericMethod(modelType);

        return Expression.Call(genericMethod, Expression.Constant(Model));
    }

    static IObservable<T> Process<T>(T template) where T : PcaBaseModel
    {
        return Observable.Using(
            () => (T)template.Clone(),
            model => Observable.Return(model).Concat(Observable.Never<T>()));
    }

    PropertyDescriptorCollection ICustomTypeDescriptor.GetProperties(Attribute[]? attributes)
    {
        var properties = TypeDescriptor.GetProperties(this, attributes, true).Cast<PropertyDescriptor>();
        var modelProperties = TypeDescriptor.GetProperties(Model, attributes)
            .Cast<PropertyDescriptor>()
            .Where(descriptor => !descriptor.IsReadOnly);
        return new PropertyDescriptorCollection(properties.Concat(modelProperties).ToArray());
    }

    PropertyDescriptorCollection ICustomTypeDescriptor.GetProperties() =>
        ((ICustomTypeDescriptor)this).GetProperties(Array.Empty<Attribute>());

    object ICustomTypeDescriptor.GetPropertyOwner(PropertyDescriptor? pd) =>
        pd == null || pd.ComponentType.IsInstanceOfType(Model) ? Model : this;

    AttributeCollection ICustomTypeDescriptor.GetAttributes() => TypeDescriptor.GetAttributes(this, true);

    string? ICustomTypeDescriptor.GetClassName() => TypeDescriptor.GetClassName(this, true);

    TypeConverter ICustomTypeDescriptor.GetConverter() => TypeDescriptor.GetConverter(this, true);

    EventDescriptor? ICustomTypeDescriptor.GetDefaultEvent() => TypeDescriptor.GetDefaultEvent(this, true);

    PropertyDescriptor? ICustomTypeDescriptor.GetDefaultProperty() => TypeDescriptor.GetDefaultProperty(this, true);

    object? ICustomTypeDescriptor.GetEditor(Type editorBaseType) => TypeDescriptor.GetEditor(this, editorBaseType, true);

    EventDescriptorCollection ICustomTypeDescriptor.GetEvents(Attribute[]? attributes) =>
        TypeDescriptor.GetEvents(this, attributes, true);

    EventDescriptorCollection ICustomTypeDescriptor.GetEvents() => TypeDescriptor.GetEvents(this, true);

    string? ICustomTypeDescriptor.GetComponentName() => TypeDescriptor.GetComponentName(this, true);
}
