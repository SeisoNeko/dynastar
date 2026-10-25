import torch


def clone_parameters(param_list):
    return [p.clone() for p in param_list]

def clone_named_parameters(param_dict):
    return {k: p.clone() for k, p in param_dict.items()}

def clone_module(module, memo=None):

    if memo is None:
        memo = {}
    if not isinstance(module, torch.nn.Module):
        return module
    clone = module.__new__(type(module))
    clone.__dict__ = module.__dict__.copy()
    clone._parameters = clone._parameters.copy()
    clone._buffers = clone._buffers.copy()
    clone._modules = clone._modules.copy()

    if hasattr(clone, '_parameters'):
        for param_key in module._parameters:
            if module._parameters[param_key] is not None:
                param = module._parameters[param_key]
                param_ptr = param.data_ptr
                if param_ptr in memo:
                    clone._parameters[param_key] = memo[param_ptr]
                else:
                    cloned = param.clone()
                    clone._parameters[param_key] = cloned
                    memo[param_ptr] = cloned

    if hasattr(clone, '_buffers'):
        for buffer_key in module._buffers:
            if clone._buffers[buffer_key] is not None and \
                    clone._buffers[buffer_key].requires_grad:
                buff = module._buffers[buffer_key]
                buff_ptr = buff.data_ptr
                if buff_ptr in memo:
                    clone._buffers[buffer_key] = memo[buff_ptr]
                else:
                    cloned = buff.clone()
                    clone._buffers[buffer_key] = cloned
                    memo[buff_ptr] = cloned

    if hasattr(clone, '_modules'):
        for module_key in clone._modules:
            clone._modules[module_key] = clone_module(
                module._modules[module_key],
                memo=memo,
            )

    if hasattr(clone, 'flatten_parameters'):
        clone = clone._apply(lambda x: x)
    return clone

def update_parameters(param_list, updates=None, updates_lambda=lambda p,up:p+up):
    if not len(updates) == len(param_list):
        msg = 'WARNING:update_parameters(): Parameters and updates have different length. ('
        msg += str(len(param_list)) + ' vs ' + str(len(updates)) + ')'
        print(msg)
    
    return [updates_lambda(p, up) if (p is not None and up is not None) else p for p, up in zip(param_list, updates)]

def update_named_parameters(param_dict, updates=None, updates_lambda=lambda p,up:p+up):
    if not len(updates) == len(param_dict):
        msg = 'WARNING:update_named_parameters(): Parameters and updates have different length. ('
        msg += str(len(param_dict)) + ' vs ' + str(len(updates)) + ')'
        print(msg)
    
    for (k,p), up in zip(param_dict.items(), updates):
        if (p is not None and up is not None):
            param_dict[k] = updates_lambda(p, up)
        else:
            param_dict[k] = p
    return param_dict

def update_module(module, updates=None, updates_lambda=lambda p,up:p+up, memo=None):
    if memo is None:
        memo = {}
    if updates is not None:
        params = list(module.parameters())
        if not len(updates) == len(list(params)):
            msg = 'WARNING:update_module(): Parameters and updates have different length. ('
            msg += str(len(params)) + ' vs ' + str(len(updates)) + ')'
            print(msg)
        for p, g in zip(params, updates):
            p.update = g

    for param_key in module._parameters:
        p = module._parameters[param_key]
        if p in memo:
            module._parameters[param_key] = memo[p]
        else:
            if p is not None and hasattr(p, 'update') and p.update is not None:
                updated = updates_lambda(p, p.updates)
                p.update = None
                memo[p] = updated
                module._parameters[param_key] = updated

    for buffer_key in module._buffers:
        buff = module._buffers[buffer_key]
        if buff in memo:
            module._buffers[buffer_key] = memo[buff]
        else:
            if buff is not None and hasattr(buff, 'update') and buff.update is not None:
                updated = buff + buff.update
                buff.update = None
                memo[buff] = updated
                module._buffers[buffer_key] = updated

    for module_key in module._modules:
        module._modules[module_key] = update_module(
            module._modules[module_key],
            updates=None,
            updates_lambda=updates_lambda,
            memo=memo,
        )

    if hasattr(module, 'flatten_parameters'):
        module._apply(lambda x: x)
    return module