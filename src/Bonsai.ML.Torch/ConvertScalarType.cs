using System;
using System.ComponentModel;
using System.Reactive.Linq;
using TorchSharp;
using static TorchSharp.torch;

namespace Bonsai.ML.Torch
{
    /// <summary>
    /// Converts the data type of the input tensor or module to the newly specified scalar type.
    /// </summary>
    /// <remarks>
    /// Converting a module converts its floating point parameters and buffers, together with those
    /// of its child modules. It replaces the parameters of the module, so a module is converted
    /// before anything which holds on to its parameters, such as an optimizer, is created.
    /// </remarks>
    [Combinator]
    [Description("Converts the data type of the input tensor or module to the newly specified scalar type.")]
    [WorkflowElementCategory(ElementCategory.Transform)]
    public class ConvertScalarType
    {
        /// <summary>
        /// The scalar type with which to convert the input tensor or module.
        /// </summary>
        [Description("The scalar type with which to convert the input tensor or module.")]
        public ScalarType Type { get; set; } = ScalarType.Float32;

        /// <summary>
        /// Converts the data type of the input tensor to the newly specified scalar type.
        /// </summary>
        public IObservable<Tensor> Process(IObservable<Tensor> source)
        {
            return source.Select(tensor => tensor.to_type(Type));
        }

        /// <summary>
        /// Converts the data type of each module in the sequence to the newly specified scalar type.
        /// </summary>
        /// <typeparam name="TModule">The type of the module.</typeparam>
        /// <param name="source">The sequence of modules to convert.</param>
        /// <returns>A sequence which is identical to the source sequence.</returns>
        public IObservable<TModule> Process<TModule>(IObservable<TModule> source) where TModule : nn.Module
        {
            return source.Select(module => module.to(Type));
        }
    }
}
