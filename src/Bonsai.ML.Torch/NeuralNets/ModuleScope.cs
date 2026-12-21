using System;
using System.Collections.Generic;
using System.Linq;
using System.Reactive.Linq;
using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace Bonsai.ML.Torch.NeuralNets;

/// <summary>
/// Tracks the modules, parameters and buffers which belong to a module defined by a workflow.
/// </summary>
/// <remarks>
/// The scope of a module is active on the current thread while the workflow of the module is being
/// subscribed to. Operators which create a component of the module resolve it through the active
/// scope, which creates the component the first time and returns the same component every other
/// time the workflow is subscribed to. Every subscription to the workflow therefore shares the
/// components of the module.
/// <para>
/// The components of a module are the ones created while the module is being created. Once the module is built, an operator which was not reached until then gets a component which does not belong to the module.
/// </para>
/// </remarks>
internal sealed class ModuleScope
{
    [ThreadStatic]
    static Frame current;

    readonly nn.Module owner;
    readonly object gate = new();
    readonly Dictionary<(object, int), nn.Module> created = [];
    readonly List<nn.Module> children = [];
    Device requestedDevice;
    ScalarType? requestedType;
    Device device;
    ScalarType? type;
    bool initialized;
    bool built;

    internal ModuleScope(nn.Module owner)
    {
        this.owner = owner;
    }

    /// <summary>
    /// Gets the activation of the scope on the current thread, or <see langword="null"/> if no
    /// workflow of a module is being subscribed to.
    /// </summary>
    internal static Frame Current => current;

    /// <summary>
    /// Marks the module as built, after which no more components are added to it.
    /// </summary>
    internal void Seal()
    {
        lock (gate)
        {
            built = true;
        }
    }

    /// <summary>
    /// Moves the module to the device and data type requested by its workflow, if any.
    /// </summary>
    internal void Move()
    {
        Device device;
        ScalarType? type;
        lock (gate)
        {
            device = requestedDevice;
            type = requestedType;
        }

        if (device is not null && type.HasValue)
            owner.to(device, type.Value);
        else if (device is not null)
            owner.to(device);
        else if (type.HasValue)
            owner.to(type.Value);

        lock (gate)
        {
            initialized = true;
        }
    }

    /// <summary>
    /// Records the device and data type the module was moved to. A value which is not specified leaves the corresponding record unchanged.
    /// </summary>
    internal void Moved(Device device, ScalarType? type)
    {
        lock (gate)
        {
            this.device = device ?? this.device;
            this.type = type ?? this.type;
        }
    }

    /// <summary>
    /// Returns a sequence which emits the module created by the operator identified by the key. Inside the workflow of a module, the module is created the first time the workflow is subscribed to and shared by every later subscription. Elsewhere, a module is created for each subscription.
    /// </summary>
    internal static IObservable<TModule> Resolve<TModule>(object key, Func<TModule> create) where TModule : nn.Module
    {
        return Observable.Defer(() =>
        {
            var module = Observable.Defer(() => Observable.Return(create()));
            var frame = current;
            return frame is null ? module : frame.Resolve(key, module);
        });
    }

    /// <summary>
    /// Activates the scope on the current thread until the returned object is disposed.
    /// </summary>
    internal IDisposable Enter()
    {
        return new Activation(new Frame(this));
    }

    /// <summary>
    /// Activates the specified frame on the current thread until the returned object is disposed.
    /// </summary>
    internal static IDisposable Restore(Frame frame)
    {
        return new Activation(frame);
    }

    /// <summary>
    /// Wraps a sequence so that it is always subscribed to in the specified frame, regardless of
    /// which scope is active when the subscription is made.
    /// </summary>
    internal static IObservable<TSource> Bind<TSource>(IObservable<TSource> source, Frame frame)
    {
        return Observable.Create<TSource>(observer =>
        {
            using (Restore(frame))
            {
                return source.SubscribeSafe(observer);
            }
        });
    }

    sealed class Activation : IDisposable
    {
        readonly Frame previous;

        internal Activation(Frame frame)
        {
            previous = current;
            current = frame;
        }

        public void Dispose()
        {
            current = previous;
        }
    }

    /// <summary>
    /// Represents one subscription to the workflow of a module.
    /// </summary>
    internal sealed class Frame
    {
        readonly ModuleScope scope;
        readonly Dictionary<object, int> occurrences = [];

        internal Frame(ModuleScope scope)
        {
            this.scope = scope;
        }

        /// <summary>
        /// Returns the module created by the operator identified by the key, creating it if this
        /// is the first subscription to the workflow which reaches the operator.
        /// </summary>
        /// <remarks>
        /// An operator which is subscribed to more than once by the same subscription to the
        /// workflow creates one module for each of those subscriptions. A module created after
        /// the module which owns the scope is built is not shared with other subscriptions.
        /// </remarks>
        internal IObservable<TModule> Resolve<TModule>(object key, IObservable<TModule> create) where TModule : nn.Module
        {
            return Observable.Defer(() =>
            {
                int occurrence;
                lock (scope.gate)
                {
                    occurrences.TryGetValue(key, out occurrence);
                    occurrences[key] = occurrence + 1;
                    if (scope.created.TryGetValue((key, occurrence), out nn.Module module))
                        return Observable.Return((TModule)module);
                }

                return create.Take(1).Do(module =>
                {
                    lock (scope.gate)
                    {
                        if (!scope.built)
                            scope.created[(key, occurrence)] = module;
                    }
                });
            });
        }

        /// <summary>
        /// Registers the module as a child of the module which owns the scope. A child without a
        /// name, or whose name is taken, is named after its position. A module which owns a scope
        /// that is already built gets no more children.
        /// </summary>
        internal TModule Register<TModule>(TModule module, string name = null) where TModule : nn.Module
        {
            lock (scope.gate)
            {
                if (ReferenceEquals(module, scope.owner) || scope.children.Contains(module) || scope.built)
                    return module;

                var index = scope.children.Count.ToString();
                var names = scope.owner.named_children().Select(child => child.name);
                if (string.IsNullOrEmpty(name) || name.IndexOf('.') >= 0 || names.Contains(name))
                    name = index;

                scope.owner.register_module(name, module);
                scope.children.Add(module);
                return module;
            }
        }

        /// <summary>
        /// Registers the module given to the operator identified by the key as a child of the module which owns the scope, and returns the module the operator registered the first time the workflow was subscribed to.
        /// </summary>
        /// <remarks>
        /// The modules given to an operator during one subscription to the workflow are told apart by their order. A module given to the operator after the module which owns the scope is built, in a position at which nothing was registered, is returned unchanged.
        /// </remarks>
        internal TModule Register<TModule>(object key, TModule module, string name) where TModule : nn.Module
        {
            lock (scope.gate)
            {
                occurrences.TryGetValue(key, out int occurrence);
                occurrences[key] = occurrence + 1;
                if (scope.created.TryGetValue((key, occurrence), out nn.Module registered))
                    return (TModule)registered;

                if (scope.built)
                    return module;

                scope.created[(key, occurrence)] = module;
                return Register(module, name);
            }
        }

        /// <summary>
        /// Requests the module which owns the scope to be moved to the specified device and data type once its workflow has been subscribed to, and returns the device and data type of the module. A value which is not specified leaves the corresponding request unchanged.
        /// </summary>
        /// <remarks>
        /// The module is moved once, when it is created. Until then the request stands for where the module is, and a request made afterwards has no effect.
        /// </remarks>
        internal ModuleAttributes GetAttributes(Device device, ScalarType? type)
        {
            lock (scope.gate)
            {
                if (!scope.initialized)
                {
                    scope.requestedDevice = device ?? scope.requestedDevice;
                    scope.requestedType = type ?? scope.requestedType;
                }

                return new ModuleAttributes(
                    scope.device ?? (scope.initialized ? null : scope.requestedDevice) ?? get_default_device(),
                    scope.type ?? (scope.initialized ? null : scope.requestedType) ?? get_default_dtype());
            }
        }

        /// <summary>
        /// Returns the parameter of the module with the specified name, registering a parameter
        /// initialized with the specified value if the module has none. A module which is
        /// already built gets no more parameters.
        /// </summary>
        internal Parameter RegisterParameter(string name, Tensor value, bool requiresGradient)
        {
            lock (scope.gate)
            {
                if (scope.owner.has_parameter(name))
                    return scope.owner.get_parameter(name);

                var parameter = CreateParameter(value, requiresGradient);
                if (!scope.built)
                    scope.owner.register_parameter(name, parameter);

                return parameter;
            }
        }

        /// <summary>
        /// Returns the buffer of the module with the specified name, registering the specified
        /// value as the buffer if the module has none. A module which is already built gets no
        /// more buffers.
        /// </summary>
        internal Tensor RegisterBuffer(string name, Tensor value, bool persistent)
        {
            lock (scope.gate)
            {
                if (scope.owner.has_buffer(name))
                    return scope.owner.get_buffer(name);

                if (!scope.built)
                    scope.owner.register_buffer(name, value, persistent);

                return value;
            }
        }
    }

    internal static string ValidateName(string name, string component)
    {
        if (string.IsNullOrEmpty(name) || name.IndexOf('.') >= 0)
        {
            throw new InvalidOperationException(
                $"A {component} of a module requires a name, which cannot contain the '.' character.");
        }

        return name;
    }

    // The parameter takes ownership of the tensor it is created from, so it is given its own copy
    internal static Parameter CreateParameter(Tensor value, bool requiresGradient)
    {
        return new Parameter(value.detach().clone(), requiresGradient);
    }
}
