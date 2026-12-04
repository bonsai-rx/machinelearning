using System.Reactive.Linq;
using static TorchSharp.torch;

namespace Bonsai.ML.Torch.Tests;

/// <summary>
/// Pairs each input with a target computed as a fixed linear function of the input.
/// </summary>
[Combinator]
public class LinearTarget
{
    public IObservable<Tuple<Tensor, Tensor>> Process(IObservable<Tensor> source)
    {
        return source.Select(x => Tuple.Create(x, 2 * x + 1));
    }
}
