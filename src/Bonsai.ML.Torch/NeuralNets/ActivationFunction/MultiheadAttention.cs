using System;
using System.ComponentModel;
using System.Reactive.Linq;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace Bonsai.ML.Torch.NeuralNets.ActivationFunction;

/// <summary>
/// Represents an operator that creates a multi-head attention mechanism.
/// </summary>
/// <remarks>
/// See <see href="https://pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html"/> for more information.
/// </remarks>
[Description("Creates a multi-head attention mechanism.")]
public class MultiheadAttention
{
    /// <summary>
    /// The dimension of the model.
    /// </summary>
    [Description("The dimension of the model.")]
    public long EmbeddedDim { get; set; }

    /// <summary>
    /// The number of parallel attention heads.
    /// </summary>
    [Range(1, int.MaxValue)]
    [Editor(DesignTypes.NumericUpDownEditor, DesignTypes.UITypeEditor)]
    [Description("The number of parallel attention heads.")]
    public long NumHeads { get; set; } = 1;

    /// <summary>
    /// The dropout probability on attended weights.
    /// </summary>
    [Description("The dropout probability on attended weights.")]
    public double Dropout { get; set; } = 0D;

    /// <summary>
    /// If true, adds a learnable bias to the input/output projection layers.
    /// </summary>
    [Description("If true, adds a learnable bias to the input/output projection layers.")]
    public bool Bias { get; set; } = true;

    /// <summary>
    /// If true, adds bias to the key and value sequences at dimension 0.
    /// </summary>
    [Description("If true, adds bias to the key and value sequences at dimension 0.")]
    public bool AddBiasKeyValue { get; set; } = false;

    /// <summary>
    /// If true, adds a new batch of zeros to the key and value sequences at dimension 1.
    /// </summary>
    [Description("If true, adds a new batch of zeros to the key and value sequences at dimension 1.")]
    public bool AddZeroAttention { get; set; } = false;

    /// <summary>
    /// The total number of features for keys.
    /// </summary>
    [Description("The total number of features for keys.")]
    public long? KeyDim { get; set; } = null;

    /// <summary>
    /// The total number of features for values.
    /// </summary>
    [Description("The total number of features for values.")]
    public long? ValueDim { get; set; } = null;

    /// <summary>
    /// Creates a Multi-head attention module.
    /// </summary>
    /// <returns></returns>
    public IObservable<TorchSharp.Modules.MultiheadAttention> Process()
    {
        return Observable.Defer(() => Observable.Return(CreateModule()));
    }

    /// <summary>
    /// Creates a Multi-head attention module.
    /// </summary>
    /// <typeparam name="T"></typeparam>
    /// <param name="source"></param>
    /// <returns></returns>
    public IObservable<TorchSharp.Modules.MultiheadAttention> Process<T>(IObservable<T> source)
    {
        return source.Select(_ => CreateModule());
    }

    private TorchSharp.Modules.MultiheadAttention CreateModule()
    {
        // The embedding dimension is divided by the number of heads in native code
        if (NumHeads <= 0)
            throw new InvalidOperationException("The number of heads must be greater than zero.");

        return MultiheadAttention(EmbeddedDim, NumHeads, Dropout, Bias, AddBiasKeyValue, AddZeroAttention, KeyDim, ValueDim);
    }
}
