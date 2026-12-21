using System;
using System.ComponentModel;
using System.Linq;
using System.Reactive.Linq;
using System.Xml.Serialization;
using TorchSharp;
using static TorchSharp.torch;

namespace Bonsai.ML.Torch
{
    /// <summary>
    /// Moves the input tensor or module to the specified device.
    /// </summary>
    /// <remarks>
    /// Moving a module replaces its parameters, so a module is moved before anything which holds
    /// on to its parameters, such as an optimizer, is created.
    /// </remarks>
    [Combinator]
    [ResetCombinator]
    [Description("Moves the input tensor or module to the specified device.")]
    [WorkflowElementCategory(ElementCategory.Transform)]
    public class ToDevice
    {
        /// <summary>
        /// The device to which the input tensor or module should be moved.
        /// </summary>
        [XmlIgnore]
        [Description("The device to which the input tensor or module should be moved.")]
        public Device Device { get; set; }

        /// <summary>
        /// Returns the input tensor moved to the specified device.
        /// </summary>
        /// <param name="source"></param>
        /// <returns></returns>
        public IObservable<Tensor> Process(IObservable<Tensor> source)
        {
            return source.Select(tensor => tensor.to(Device));
        }

        /// <summary>
        /// Moves each module in the sequence to the specified device, together with its child
        /// modules, parameters and buffers.
        /// </summary>
        /// <typeparam name="TModule">The type of the module.</typeparam>
        /// <param name="source">The sequence of modules to move.</param>
        /// <returns>A sequence which is identical to the source sequence.</returns>
        public IObservable<TModule> Process<TModule>(IObservable<TModule> source) where TModule : nn.Module
        {
            return source.Select(module => module.to(Device));
        }
    }
}