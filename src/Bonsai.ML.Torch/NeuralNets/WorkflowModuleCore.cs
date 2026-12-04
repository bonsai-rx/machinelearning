using System;
using System.Reactive.Linq;
using System.Runtime.ExceptionServices;
using static TorchSharp.torch;

namespace Bonsai.ML.Torch.NeuralNets;

/// <summary>
/// Implements the behavior shared by modules defined by a workflow, regardless of the number of
/// inputs they take.
/// </summary>
/// <typeparam name="TResult">The type of the output of the module.</typeparam>
/// <remarks>
/// The module keeps one subscription to its workflow, driven by the inputs of each call. The
/// components created by the workflow while the module is being created belong to the module.
/// </remarks>
internal sealed class WorkflowModuleCore<TResult> : IDisposable
{
    readonly nn.Module owner;
    readonly ModuleScope scope;
    readonly Func<IObservable<TResult>> connect;
    IDisposable subscription;
    Exception error;
    TResult result;
    bool hasResult;

    internal WorkflowModuleCore(nn.Module owner, Func<IObservable<TResult>> connect)
    {
        this.owner = owner;
        this.connect = connect;
        scope = new ModuleScope(owner);
        Connect();

        // The components of the module are the ones created by this first subscription
        scope.Seal();
    }

    void Connect()
    {
        error = null;

        // The tensors created while subscribing to the workflow are held by the workflow, so they
        // outlive any dispose scope which is open where the module is created or moved
        using var tensors = NewDisposeScope();
        try
        {
            using (scope.Enter())
            {
                subscription = connect().Subscribe(
                    value =>
                    {
                        result = value;
                        hasResult = true;
                    },
                    ex => error = ex);
            }
        }
        finally
        {
            tensors.Detach(tensors.DisposablesView);
        }
    }

    /// <summary>
    /// Moves the module to the device and data type requested by its workflow. The module is
    /// moved after its components have been created and before it is used, since moving a module
    /// replaces its parameters.
    /// </summary>
    internal void Move()
    {
        try
        {
            scope.Move();
        }
        catch
        {
            owner.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Records the device and data type the module was moved to and subscribes to the workflow again.
    /// </summary>
    internal void Moved(Device device, ScalarType? type)
    {
        scope.Moved(device, type);
        Reset();
    }

    /// <summary>
    /// Subscribes to the workflow again. The workflow holds on to the parameters and buffers it
    /// was given, which are replaced when the module is moved to another device or data type.
    /// </summary>
    internal void Reset()
    {
        subscription.Dispose();
        Connect();
    }

    /// <summary>
    /// Prepares the module to receive the inputs of a call.
    /// </summary>
    internal void Begin()
    {
        result = default;
        hasResult = false;
    }

    /// <summary>
    /// Returns the output of the workflow for the inputs of the current call.
    /// </summary>
    internal TResult End()
    {
        if (error is not null)
        {
            // An error terminates the subscription, which is renewed so the module can be called again
            var exception = error;
            Reset();
            ExceptionDispatchInfo.Capture(exception).Throw();
        }

        if (!hasResult)
        {
            throw new InvalidOperationException(
                $"The workflow of the module '{owner.GetName()}' did not produce an output before the call returned. " +
                "A workflow which responds asynchronously, or which does not respond to every input, can only be applied to a sequence.");
        }

        var value = result;
        result = default;
        return value;
    }

    /// <summary>
    /// Creates a sequence which subscribes to the workflow with the components of the module.
    /// </summary>
    /// <param name="selector">
    /// The function which builds the output sequence of the workflow. The function receives the
    /// scope which is active where the module is applied, in which its input sequences must be
    /// subscribed to.
    /// </param>
    internal IObservable<TResult> Apply(Func<ModuleScope.Frame, IObservable<TResult>> selector)
    {
        return Observable.Create<TResult>(observer =>
        {
            var output = selector(ModuleScope.Current);
            using (scope.Enter())
            {
                return output.SubscribeSafe(observer);
            }
        });
    }

    public void Dispose()
    {
        subscription.Dispose();
    }
}
