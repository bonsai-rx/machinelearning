using System.Reflection;
using static TorchSharp.torch;

namespace Bonsai.ML.Pca.Torch.Tests;

internal static class ModelConfiguration
{
    // The properties which make up the configuration of a model
    public static PropertyInfo[] GetProperties(PcaBaseModel model)
    {
        return model.GetType()
            .GetProperties()
            .Where(property => property.SetMethod is { IsPublic: true })
            .ToArray();
    }

    // Sets every configuration property of the model to a value other than its default
    public static void SetNonDefaultValues(PcaBaseModel model)
    {
        var defaults = Activator.CreateInstance(model.GetType());
        foreach (var property in GetProperties(model))
        {
            var type = property.PropertyType;
            object value =
                type == typeof(int) ? 3 :
                type == typeof(int?) ? 5 :
                type == typeof(double) ? 0.25 :
                type == typeof(double?) ? 0.75 :
                type == typeof(ScalarType) ? ScalarType.Float64 :
                type == typeof(Device) ? new Device(TorchSharp.DeviceType.CPU) :
                type == typeof(Generator) ? new Generator(1) :
                throw new NotSupportedException($"No test value for {model.GetType().Name}.{property.Name} of type {type}.");

            Assert.AreNotEqual(property.GetValue(defaults), value, $"{model.GetType().Name}.{property.Name}");
            property.SetValue(model, value);
        }
    }
}
