import torch
import torch.nn.functional as F
import numpy as np
import torch.nn as nn
import copy
import utils
import train
import gaussian
import mia
from torch.utils.data import DataLoader
from torch.nn.utils import clip_grad_norm_

def distribution_shift_for_one_round(model, data_by_class, z_by_class, mean_by_class, 
                             cov_by_class, Gaussian_prob_by_class, remaining_index, all_unlearning_index, args):
    
    
    update_mean_by_class = []
    update_cov_by_class = []
    update_weight = []
    for k in range(args.CLASS_COUNT):
        mean = mean_by_class[k]
        cov = cov_by_class[k]
        discard_z = z_by_class[k][all_unlearning_index[k]]
        update_mean, update_cov = gaussian.gaussian_update(mean, cov, z_by_class[k], discard_z)
        update_mean_by_class.append(update_mean)
        update_cov_by_class.append(update_cov)
        
    update_mean_by_class
        
    class_length_weight = [len(remaining_index[k])/len(data_by_class[k]) for k in range(args.CLASS_COUNT)]

    
    for k in range(args.CLASS_COUNT):
        gaussian_prob_update_by_class = []
        for j in range(args.CLASS_COUNT): 
              
                gaussian_prob_update_other_class = gaussian.gaussian_prob(z_by_class[k], update_mean_by_class[j], update_cov_by_class[j])

                gaussian_prob_update_by_class.append(np.array(gaussian_prob_update_other_class))
                
        gaussian_prob_update_by_class = torch.from_numpy(np.array(gaussian_prob_update_by_class))
        
        gaussian_prob_update_by_class = gaussian_prob_update_by_class.cuda()
        
        gaussian_matrix = torch.div(gaussian_prob_update_by_class,Gaussian_prob_by_class[k] + 1e-8)
        
        update_weight.append(torch.mul(torch.from_numpy(np.array(class_length_weight).reshape(-1,1)).cuda(),gaussian_matrix))
    
    size_remaining = np.sum([len(remaining_index[i]) for i in range(args.CLASS_COUNT)])
    
    forget_weights = torch.tensor([])
    forget_data = []    
    for k in range(args.CLASS_COUNT):
    
        forget_data += [data_by_class[k][all_unlearning_index[k][i]] for i in range(len(all_unlearning_index[k]))]   
        forget_weights = torch.concatenate((forget_weights.cuda(), update_weight[k].T[all_unlearning_index[k]]),0)
        forget_weights = forget_weights.cpu()
        
    forget_data_loader = DataLoader(forget_data, batch_size=128, shuffle=False, num_workers=3)
    weight_loader = DataLoader(forget_weights, batch_size=128, shuffle=False, num_workers=3)
    
    forget_criterion = nn.CrossEntropyLoss(reduction='sum')

    update_criterion = nn.KLDivLoss(reduction='batchmean')
    correct = 0
    total = 0
    
    correct = 0
    total = 0
    for i, ((data, y), (weight)) in enumerate(zip(forget_data_loader, weight_loader)):     
        data = data.cuda() 
        y = y.type(torch.LongTensor)  
        y = y.cuda()   
        output = model(data)   
        update_logits = output * weight.cuda()
        update_logits = update_logits.detach()
        
        _, predicted = torch.max(update_logits.data,dim=1)
        
        for i in range(len(predicted)):
            total += 1
            if predicted[i] == y[i]:
                correct += 1 
                
    print('The prior accuracy is: ', correct/total)
        
    for i, ((data, y), (weight)) in enumerate(zip(forget_data_loader, weight_loader)):     
        data = data.cuda() 
        y = y.type(torch.LongTensor)  
        y = y.cuda()   
        output = model(data)   
        update_logits = output * weight.cuda()
        update_logits = update_logits.detach()
        
        _, predicted = torch.max(update_logits.data,dim=1)
        
        for i in range(len(predicted)):
            total += 1
            if predicted[i] == y[i]:
                correct += 1 
        
        
        total_loss = args.LOSS_WEIGHT1 * y.size(0) / size_remaining * \
            update_criterion(F.log_softmax(update_logits.data,dim=1), F.softmax(output,dim=1))/len(forget_data_loader) -\
                args.LOSS_WEIGHT2 / size_remaining * forget_criterion(output, y)
        
        total_loss.backward() 
        
          
      
    return model


def unlearning_for_one_round(learning_rate, round, init_grad_model, init_model, update_model, size_remaining, args):
    
    
    
    norm_model = copy.deepcopy(init_model)
    
    initial_model_with_grad = copy.deepcopy(init_model)
    initial_model_with_grad = utils.copy_model_and_grads(init_model, initial_model_with_grad)
    
    for (name1, param1), (name3, param3), (name4, param4) in zip(norm_model.named_parameters(), init_model.named_parameters(), init_grad_model.named_parameters()):
                
            assert name1 == name3
            
            assert name3 == name4
        
            param1.grad = param4.grad/size_remaining + param3.grad

    max_param_value = 0
    for param in norm_model.parameters():
        param_value_max = param.data.abs().max()
        if max_param_value is None or param_value_max > max_param_value:
            max_param_value = param_value_max

    
    learning_rate = torch.sqrt(max_param_value) / (args.K * np.sqrt(args.ROUND))
    
    total_norm = clip_grad_norm_(norm_model.parameters(), max_norm=1e6, norm_type=2)
        
    if round >= 0:
            
        with torch.no_grad():
            
            for (name3, param3), (name4, param4) in zip(init_model.named_parameters(), init_grad_model.named_parameters()):
                
                assert name3 == name4
                
                perturbation = torch.sqrt(max_param_value) * np.sqrt(2 * np.log(1.25 / args.delta)) / args.eposilon
            
                param3.data -= learning_rate * (param4.grad /(size_remaining * total_norm.item()) + param3.grad/total_norm.item()) - perturbation
                
        update_model = init_model   
    
    return update_model, initial_model_with_grad
        
        
def unlearning_test(data_by_class, model, remaining_index, unlearning_request, test_loader, args):

    model.eval()
    remain_data = []
    for k in range(args.CLASS_COUNT):
        remain_data += [data_by_class[k][remaining_index[k][i]] for i in range(len(remaining_index[k]))]    
    remain_data_loader = DataLoader(remain_data, batch_size=32, shuffle=True, num_workers=3)

    forget_data = []
    for k in range(args.CLASS_COUNT):
        forget_data += [data_by_class[k][unlearning_request[k][i]] for i in range(len(unlearning_request[k]))]     
    forget_data_loader = DataLoader(forget_data, batch_size=32, shuffle=True, num_workers=3)
        
    remain_acc = train.test(model, remain_data_loader)
    print('The remaining accuracy is: ', remain_acc)
    
    forget_acc = train.test(model, forget_data_loader)
    print('The forgetting accuracy is: ', forget_acc)
    
    test_acc = train.test(model, test_loader)
    print('The test accuracy is: ', test_acc)
    
    asr = mia.SVC_MIA_efficacy(remain_data, forget_data, test_loader, model)
    
    torch.cuda.empty_cache() 
    
    return remain_acc, forget_acc, test_acc, asr
              