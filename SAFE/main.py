import torch
import numpy as np
import time
import copy
import dataset
import utils 
import Model
import train
import gaussian
import unlearning
import config
import pandas as pd

def main(): 
    all_results = []
    for seed in range(10):
        
        utils.random_setting(seed)

        data = dataset.data_construction(config.DATASET)    
        
        loaders = data.construct_data()
        
        data_by_class = data.data_by_class
        
        # if config.DATASET == 'Digit' or config.DATASET == 'Fashion':
        #     model = Model.CNN()
        # else:
        #     model = Model.ResNet18()  
        #init_model = train.train(model, loaders['train'], 10, 1e-4) 
        
        model_savepath = '../original_model/' + config.DATASET + 'seed' + 'original' + '.pt'
                
        init_model = torch.load(model_savepath)
        
        
        all_unlearning_index, unlearning_index, remaining_index = gaussian.unlearning_request_generate(data_by_class, config.ROUND, config.REQUEST)


        Initial_z_by_class, Initial_Gaussian_Mean_by_class, Initial_Gaussian_Cov_by_class = gaussian.initial_gaussian(data_by_class)

        Gaussian_prob_by_class = gaussian.initial_gaussian_prob(Initial_z_by_class, Initial_Gaussian_Mean_by_class, Initial_Gaussian_Cov_by_class)

        original_model = copy.deepcopy(init_model)
        
        remain_acc_list, forget_acc_list, test_acc_list = [], [], []
        remain_js_list, forget_js_list, test_js_list = [], [], []
        asr_list = []
        
        init_grad_model = copy.deepcopy(original_model)
            
        init_grad_model = train.get_loss(data_by_class, init_grad_model)
        
        all_time = []
        for t in range(config.ROUND):
            
            print('The round is ', t)
            
            init_model = copy.deepcopy(original_model)

            size_remaining = np.sum([len(remaining_index[t][i]) for i in range(config.CLASS_COUNT)])
            size_forget = np.sum([len(all_unlearning_index[t][i]) for i in range(config.CLASS_COUNT)])
            
            if t == 0:
                update_model = copy.deepcopy(init_model)
                initial_model_with_grad = copy.deepcopy(init_model)
                total_norm = 1
                size_remaining_before = 0
                
            
            start_time = time.time()
            
            init_model = unlearning.distribution_shift_for_one_round(init_model, data_by_class, Initial_z_by_class, Initial_Gaussian_Mean_by_class, 
                                        Initial_Gaussian_Cov_by_class, Gaussian_prob_by_class, remaining_index[t], unlearning_index[t], all_unlearning_index[t])
            time2 = time.time()
            print('The time 1 is ', time2 - start_time)
            
            

            init_model.train()
            
            update_model, initial_model_with_grad, total_norm = unlearning.unlearning_for_one_round(t, total_norm, init_grad_model.cuda(), initial_model_with_grad.cuda(), 
                                        init_model.cuda(), update_model.cuda(), size_remaining, size_forget, size_remaining_before)

            
            size_remaining_before = size_remaining
            
            run_time = time.time() - start_time
            
            print('The run time is ', run_time)
            
            all_time.append(run_time)
             
            print('After unlearning')
            remain_acc, forget_acc, test_acc, asr = unlearning.unlearning_test(data_by_class, update_model, remaining_index[t], all_unlearning_index[t], loaders['test'])

            retrain_model_savepath = '../retrain_model/' + config.DATASET + 'seed' + str(seed) + 'round' + str(t) + 'retrain' + '.pt'
                
            retrain_model = torch.load(retrain_model_savepath)
            
            remain_js, forget_js, test_js = unlearning.js_comparison(update_model, retrain_model, data_by_class, remaining_index[t], all_unlearning_index[t], loaders['test'])
            
            remain_acc_list.append(remain_acc)
            forget_acc_list.append(forget_acc)
            test_acc_list.append(test_acc)
            
            remain_js_list.append(remain_js)
            forget_js_list.append(forget_js)
            test_js_list.append(test_js)
            
            
            asr_list.append(asr)
            
            torch.cuda.empty_cache()
        
        results = np.array([remain_acc_list, forget_acc_list, test_acc_list, asr_list, remain_js_list, forget_js_list, test_js_list, all_time])
        all_results.append(results)
        df = pd.DataFrame(results.T, columns=['Remain_update', 'Forget_update', 'Test_update', 'asr', 'Remain_JS', 'Forget_JS', 'Test_JS', 'Time'])

        df.to_csv('../Results/results' + config.DATASET + 'seed' + str(seed) + 'ou' + '.csv', index=True)
    
if __name__ == "__main__": 
    
    main()