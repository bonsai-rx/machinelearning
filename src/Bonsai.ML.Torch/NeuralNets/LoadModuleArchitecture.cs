using System;
using System.ComponentModel;
using System.Reactive.Linq;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;
using System.Xml.Serialization;

namespace Bonsai.ML.Torch.NeuralNets;

/// <summary>
/// Loads a neural network module from a specified architecture.
/// </summary>
/// <remarks>
/// Inside the workflow of a module, the neural network module is loaded once and shared by every subscription to the workflow.
/// </remarks>
[Combinator]
[Description("Loads a neural network module from a specified architecture.")]
[WorkflowElementCategory(ElementCategory.Source)]
public class LoadModuleArchitecture
{
    /// <summary>
    /// The model architecture to load.
    /// </summary>
    [Description("The model architecture to load.")]
    public Architecture.ModelArchitecture ModelArchitecture { get; set; }

    /// <summary>
    /// The device on which to load the model.
    /// </summary>
    [Description("The device on which to load the model.")]
    [XmlIgnore]
    public Device Device { get; set; }

    /// <summary>
    /// The optional path to the model weights file.
    /// </summary>
    [Description("The optional path to the model weights file.")]
    [Editor("Bonsai.Design.OpenFileNameEditor, Bonsai.Design", DesignTypes.UITypeEditor)]
    public string ModelWeightsPath { get; set; }

    /// <summary>
    /// The number of classes in the dataset.
    /// </summary>
    [Range(1, int.MaxValue)]
    [Editor(DesignTypes.NumericUpDownEditor, DesignTypes.UITypeEditor)]
    [Description("The number of classes in the dataset.")]
    public int NumClasses { get; set; } = 10;

    /// <summary>
    /// Loads the neural network module from the specified architecture.
    /// </summary>
    /// <returns>A sequence containing the neural network module.</returns>
    /// <exception cref="InvalidOperationException">The number of classes is not greater than zero.</exception>
    /// <exception cref="ArgumentException">The model architecture is not supported.</exception>
    public IObservable<Module<Tensor, Tensor>> Process()
    {
        return ModuleScope.Resolve(this, () =>
        {
            var device = Device;
            var numClasses = NumClasses;
            if (numClasses <= 0)
                throw new InvalidOperationException("The number of classes must be greater than zero.");

            Module<Tensor, Tensor> module = ModelArchitecture switch
            {
                Architecture.ModelArchitecture.AlexNet => new Architecture.AlexNet("alexnet", numClasses, device),
                Architecture.ModelArchitecture.MobileNet => new Architecture.MobileNet("mobilenet", numClasses, device),
                Architecture.ModelArchitecture.Mnist => new Architecture.Mnist("mnist", numClasses, device),
                _ => throw new ArgumentException($"Model {ModelArchitecture} not supported.")
            };

            if (!string.IsNullOrEmpty(ModelWeightsPath))
                module.load(ModelWeightsPath);

            return module;
        });
    }
}