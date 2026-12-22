using System;
using System.ComponentModel;
using System.Reactive.Linq;
using TorchSharp;
using static TorchSharp.torch;
using static TorchSharp.torch.optim.lr_scheduler;

namespace Bonsai.ML.Torch.NeuralNets;

/// <summary>
/// Represents an operator that performs a single optimization step using the specified optimizer.
/// </summary>
[Combinator]
[Description("Performs a single optimization step.")]
[WorkflowElementCategory(ElementCategory.Sink)]
public class OptimizationStep
{
    /// <summary>
    /// Performs a single step using the specified optimizer.
    /// </summary>
    /// <param name="source"></param>
    /// <returns></returns>
    public IObservable<T> Process<T>(IObservable<T> source) where T : optim.Optimizer
    {
        return source.Do(input => input.step());
    }

    /// <summary>
    /// Performs a single step using the specified learning rate scheduler.
    /// </summary>
    /// <param name="source"></param>
    /// <returns></returns>
    public IObservable<LRScheduler> Process(IObservable<LRScheduler> source)
    {
        return source.Do(input => input.step());
    }

    /// <summary>
    /// Performs a single step of the learning rate scheduler using the current value of the metric
    /// that the scheduler monitors.
    /// </summary>
    /// <param name="source">A sequence of pairs of the learning rate scheduler and the value of the metric.</param>
    /// <returns>The source sequence, after the step has been performed.</returns>
    public IObservable<Tuple<LRScheduler, double>> Process(IObservable<Tuple<LRScheduler, double>> source)
    {
        return source.Do(input => input.Item1.step(input.Item2));
    }

    /// <summary>
    /// Performs a single step of the learning rate scheduler using the current value of the metric
    /// that the scheduler monitors.
    /// </summary>
    /// <param name="source">A sequence of pairs of the learning rate scheduler and a scalar tensor with the value of the metric.</param>
    /// <returns>The source sequence, after the step has been performed.</returns>
    public IObservable<Tuple<LRScheduler, Tensor>> Process(IObservable<Tuple<LRScheduler, Tensor>> source)
    {
        return source.Do(input => input.Item1.step(input.Item2.ToDouble()));
    }
}
