using System;
using System.ComponentModel;
using System.Reactive.Linq;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace Bonsai.ML.Torch.NeuralNets.Padding;

/// <summary>
/// Represents an operator that creates a 1D constant padding module.
/// </summary>
/// <remarks>
/// See <see href="https://pytorch.org/docs/stable/generated/torch.nn.ConstantPad1d.html"/> for more information.
/// </remarks>
[Description("Creates a 1D constant padding module.")]
public class ConstantPad1D
{
    /// <summary>
    /// The size of the padding.
    /// </summary>
    [Description("The size of the padding.")]
    [TypeConverter(typeof(NumericRecordConverter))]
    public (long, long) PaddingSize { get; set; }

    /// <summary>
    /// The value to pad with.
    /// </summary>
    [Description("The value to pad with.")]
    public double Value { get; set; }

    /// <summary>
    /// Creates a 1D constant padding module.
    /// </summary>
    /// <returns></returns>
    public IObservable<TorchSharp.Modules.ConstantPad1d> Process()
    {
        return Observable.Defer(() => Observable.Return(ConstantPad1d(PaddingSize, Value)));
    }

    /// <summary>
    /// Creates a 1D constant padding module.
    /// </summary>
    /// <typeparam name="T"></typeparam>
    /// <param name="source"></param>
    /// <returns></returns>
    public IObservable<TorchSharp.Modules.ConstantPad1d> Process<T>(IObservable<T> source)
    {
        return source.Select(_ => ConstantPad1d(PaddingSize, Value));
    }
}
