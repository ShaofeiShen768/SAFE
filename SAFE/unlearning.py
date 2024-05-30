import torch
from torch import optim
import torch.nn.functional as F
import random
import numpy as np
import torch.nn as nn
import torchvision.transforms as T
import time
import copy
from torchvision.transforms import ToTensor
import matplotlib.pyplot as plt
from matplotlib import pyplot
import dataset
import utils
import Model
import train
import gaussian
import config
import mia
from torch.utils.data import DataLoader
from torch.nn.utils import clip_grad_norm_
from scipy.spatial.distance import jensenshannon



def distribution_shift_for_one_round(model, data_by_class, z_by_class, mean_by_class, 
                             cov_by_class, Gaussian_prob_by_class, remaining_index, unlearning_request, all_unlearning_index, logits_by_class = None, targets_by_class = None):
    
    update_mean_by_class = []
    update_cov_by_class = []
    update_weight = []
    for k in range(config.CLASS_COUNT):
        mean = mean_by_class[k]
        cov = cov_by_class[k]
        discard_z = z_by_class[k][all_unlearning_index[k]]
        update_mean, update_cov = gaussian.gaussian_update(mean, cov, len(z_by_class[k]), discard_z)
        update_mean_by_class.append(update_mean)
        update_cov_by_class.append(update_cov)
        
    class_length_weight = [len(remaining_index[k])/len(data_by_class[k]) for k in range(config.CLASS_COUNT)]
    
    for k in range(config.CLASS_COUNT):
        gaussian_prob_update_by_class = []
        for j in range(config.CLASS_COUNT): 
              
                gaussian_prob_update_other_class = gaussian.gaussian_prob(z_by_class[k], update_mean_by_class[j], update_cov_by_class[j])

                gaussian_prob_update_by_class.append(np.array(gaussian_prob_update_other_class))
                
        gaussian_prob_update_by_class = torch.from_numpy(np.array(gaussian_prob_update_by_class))
        
        gaussian_prob_update_by_class = gaussian_prob_update_by_class.cuda()
        
        gaussian_matrix = torch.div(gaussian_prob_update_by_class,Gaussian_prob_by_class[k] + 1e-8)
        
        update_weight.append(torch.mul(torch.from_numpy(np.array(class_length_weight).reshape(-1,1)).cuda(),gaussian_matrix))
    
    size_remaining = np.sum([len(remaining_index[i]) for i in range(config.CLASS_COUNT)])
    
    forget_weights = torch.tensor([])
    forget_data = []    
    for k in range(config.CLASS_COUNT):
    
        forget_data += [data_by_class[k][all_unlearning_index[k][i]] for i in range(len(all_unlearning_index[k]))]   
        forget_weights = torch.concatenate((forget_weights.cuda(), update_weight[k].T[all_unlearning_index[k]]),0)
        forget_weights = forget_weights.cpu()
        
    forget_data_loader = DataLoader(forget_data, batch_size=128, shuffle=False, num_workers=3)
    weight_loader = DataLoader(forget_weights, batch_size=128, shuffle=False, num_workers=3)
    
    forget_criterion = nn.CrossEntropyLoss(reduction='sum')

    update_criterion = nn.KLDivLoss(reduction='batchmean')
    
    for i, ((data, y), (weight)) in enumerate(zip(forget_data_loader, weight_loader)):     
        data = data.cuda() 
        y = y.type(torch.LongTensor)  
        y = y.cuda()   
        output = model(data)   
        update_logits = output * weight.cuda()
        update_logits = update_logits.detach()
        
        total_loss = config.LOSS_WEIGHT * y.size(0) / size_remaining * \
            update_criterion(F.log_softmax(update_logits.data,dim=1), F.softmax(output,dim=1))/len(forget_data_loader) -\
                1 / size_remaining * forget_criterion(output, y)
        
        total_loss.backward() 
            
      
    return model

        

def unlearning_for_one_round(round, total_norm_before, init_grad_model,  init_model_before, init_model, update_model, size_remaining, size_forget, size_remaining_before):
    
    
    
    norm_model = copy.deepcopy(init_model)
    
    initial_model_with_grad = copy.deepcopy(init_model)
    initial_model_with_grad = utils.copy_model_and_grads(init_model, initial_model_with_grad)
    
    for (name1, param1), (name3, param3), (name4, param4) in zip(norm_model.named_parameters(), init_model.named_parameters(), init_grad_model.named_parameters()):
                
            assert name1 == name3
            
            assert name3 == name4
        
            param1.grad = param4.grad/size_remaining + param3.grad
            
    max_grad = 0
    max_param_value = 0
    for param in norm_model.parameters():
        if param.grad is not None:
            grad_max = param.grad.data.abs().max()
            if max_grad is None or grad_max > max_grad:
                max_grad = grad_max
            
        param_value_max = param.data.abs().max()
        if max_param_value is None or param_value_max > max_param_value:
            max_param_value = param_value_max

    print('max_grad:', max_grad)
    print('max_param_value:', max_param_value)
    
    learning_rate = torch.sqrt(max_param_value) / (4 * np.sqrt(config.ROUND))
    
    print('learning_rate:', learning_rate)
    
    total_norm = clip_grad_norm_(norm_model.parameters(), max_norm=1e6, norm_type=2)
    
    print('Total norm is ', total_norm.item())
        
    if round == 0:
            
        with torch.no_grad():
            
            for (name3, param3), (name4, param4) in zip(init_model.named_parameters(), init_grad_model.named_parameters()):
                
                assert name3 == name4
            
                param3.data -= learning_rate * (param4.grad /(size_remaining * total_norm.item()) + param3.grad/total_norm.item())
                
        update_model = init_model       
    else:
                
        with torch.no_grad(): 
            for (name1, param1), (name2, param2), (name3, param3), (name4, param4) in zip(update_model.named_parameters(), init_model_before.named_parameters(), 
                                                                         init_model.named_parameters(), init_grad_model.named_parameters()):
                
                assert name1 == name2
                
                assert name2 == name3
                
                assert name3 == name4
                
                param1.data -= learning_rate * (param4.grad/ (size_remaining * total_norm.item()) - param4.grad/(size_remaining_before * total_norm_before.item())+
                                                param3.grad/total_norm.item() - param2.grad/total_norm_before.item())
            
    
    
    return update_model, initial_model_with_grad, total_norm
        
        
def unlearning_test(data_by_class, model, remaining_index, unlearning_request, test_loader):

    model.eval()
    remain_update_logits = torch.tensor([])
    forget_update_logits = torch.tensor([])
    remain_data = []
    for k in range(config.CLASS_COUNT):
    
        remain_data += [data_by_class[k][remaining_index[k][i]] for i in range(len(remaining_index[k]))]   
           
    remain_data_loader = DataLoader(remain_data, batch_size=32, shuffle=True, num_workers=3)

    forget_data = []
    for k in range(config.CLASS_COUNT):
    
        forget_data += [data_by_class[k][unlearning_request[k][i]] for i in range(len(unlearning_request[k]))]     
    forget_data_loader = DataLoader(forget_data, batch_size=32, shuffle=True, num_workers=3)

    
    
    remain_update_logits = torch.tensor([])
    forget_update_logits = torch.tensor([])
    for i, (data, y) in enumerate(remain_data_loader):       
        data = data.cuda() 
 
        output = model(data)   
        remain_update_logits = torch.cat((remain_update_logits, output.detach().cpu()),dim=0)
    
    for i, (data, y) in enumerate(forget_data_loader):       
        data = data.cuda() 
  
        output = model(data)   
        forget_update_logits = torch.cat((forget_update_logits, output.detach().cpu()),dim=0)

        
    remain_acc = train.test(model, remain_data_loader)
    print('The remaining accuracy is: ', remain_acc)
    
    forget_acc = train.test(model, forget_data_loader)
    print('The forgetting accuracy is: ', forget_acc)
    
    test_acc = train.test(model, test_loader)
    print('The test accuracy is: ', test_acc)
    
    asr = mia.SVC_MIA_efficacy(remain_data, forget_data, test_loader, model)
    
    return remain_acc, forget_acc, test_acc, asr
              
        
        

def js_comparison(update_model, retrain_model, data_by_class, remaining_index, unlearning_request, test_loader):
    
    update_model.eval()
    retrain_model.eval()
    remain_update_logits = torch.tensor([])
    forget_update_logits = torch.tensor([])
    remain_data = []
    for k in range(config.CLASS_COUNT):
    
        remain_data += [data_by_class[k][remaining_index[k][i]] for i in range(len(remaining_index[k]))]   
           
    remain_data_loader = DataLoader(remain_data, batch_size=32, shuffle=True, num_workers=3)

    forget_data = []
    for k in range(config.CLASS_COUNT):
    
        forget_data += [data_by_class[k][unlearning_request[k][i]] for i in range(len(unlearning_request[k]))]     
    forget_data_loader = DataLoader(forget_data, batch_size=32, shuffle=True, num_workers=3)

    remain_update_logits = torch.tensor([])
    remain_retrain_logits = torch.tensor([])
    forget_update_logits = torch.tensor([])
    forget_retrain_logits = torch.tensor([])
    test_update_logits = torch.tensor([])
    test_retrain_logits = torch.tensor([])
    for i, (data, y) in enumerate(remain_data_loader):       
        data = data.cuda() 
 
        update_output = update_model(data) 
        retrain_output = retrain_model(data)  
        remain_update_logits = torch.cat((remain_update_logits, update_output.detach().cpu()),dim=0)
        remain_retrain_logits = torch.cat((remain_retrain_logits, retrain_output.detach().cpu()),dim=0)
    
    remain_js = calculate_js(remain_update_logits, remain_retrain_logits)
    
    for i, (data, y) in enumerate(forget_data_loader):       
        data = data.cuda() 
  
        update_output = update_model(data)
        retrain_output = retrain_model(data)
        forget_update_logits = torch.cat((forget_update_logits, update_output.detach().cpu()),dim=0)
        forget_retrain_logits = torch.cat((forget_retrain_logits, retrain_output.detach().cpu()),dim=0)
    
    forget_js = calculate_js(forget_update_logits, forget_retrain_logits)

    for i, (data, y) in enumerate(test_loader):
        data = data.cuda() 
  
        update_output = update_model(data)
        retrain_output = retrain_model(data)
        test_update_logits = torch.cat((test_update_logits, update_output.detach().cpu()),dim=0)
        test_retrain_logits = torch.cat((test_retrain_logits, retrain_output.detach().cpu()),dim=0)
        
    test_js = calculate_js(test_update_logits, test_retrain_logits)

    print('The remaining js is: ', remain_js)
    print('The forgetting js is: ', forget_js)
    print('The test js is: ', test_js)
    
    return remain_js, forget_js, test_js


def calculate_js(update_logits, retrain_logits):
    
    
    update_logits = torch.softmax(update_logits, dim=1)
    retrain_logits = torch.softmax(retrain_logits, dim=1)
    update_logits = update_logits.numpy()
    retrain_logits = retrain_logits.numpy()
    
    js = [js_divergence(update_logits[i], retrain_logits[i]) for i in range(len(update_logits))]
    js = np.mean(js)
    return js 

def kl_divergence(P, Q):

    epsilon = 1e-10 
    P_safe = np.maximum(P, epsilon)
    Q_safe = np.maximum(Q, epsilon)
    return np.sum(P_safe * np.log(P_safe / Q_safe))

def js_divergence(P, Q):

    epsilon = 1e-10 
    P_safe = np.maximum(P, epsilon)
    Q_safe = np.maximum(Q, epsilon)
    M = 0.5 * (P_safe + Q_safe)
    return 0.5 * kl_divergence(P_safe, M) + 0.5 * kl_divergence(Q_safe, M)
