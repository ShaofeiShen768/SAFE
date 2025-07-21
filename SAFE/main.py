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
import pandas as pd
import argparse

parser = argparse.ArgumentParser(description='Data-free Knowledge Distillation')
parser.add_argument('--CLASS_COUNT', default=10, type=int, help='number of classes')
parser.add_argument('--GAUSSIAN_DIMENSION', default=2, type=int, help='dimension of Gaussian distribution')
parser.add_argument('--ROUND', default=20, type=int, help='number of rounds')
parser.add_argument('--REQUEST', default=40, type=int, help='number of requests')
parser.add_argument('--DATASET', default='CIFAR10', type=str)
parser.add_argument('--K', default=4, type=float, help='hyperparameter for unlearning learning rate')
parser.add_argument('--LOSS_WEIGHT1', default=10000, type=int, help='weight for retention loss')
parser.add_argument('--LOSS_WEIGHT2', default=1, type=int, help='weight for forgetting loss')
parser.add_argument('--delta', default=1, type=int, help='delta for gaussian distribution')
parser.add_argument('--eposilon', default=20000, type=int, help='epsilon for gaussian distribution')

def main(): 
    
    args = parser.parse_args()
    
    all_results = []
    for seed in range(10):
        
        utils.random_setting(seed)

        data = dataset.data_construction(args.DATASET, args)    
        
        loaders = data.construct_data()
        
        data_by_class = data.data_by_class
        
        if args.DATASET == 'Digit' or args.DATASET == 'Fashion':
            init_model = Model.CNN()
        elif args.DATASET == 'CIFAR10_Feature' or args.DATASET == 'SST':
            init_model = Model.LR()
        elif args.DATASET == 'Tiny_Imagenet' or args.DATASET == 'CIFAR10':
            init_model = Model.ResNet18(num_classes = args.CLASS_COUNT)
            
        # trained_model = train.train(init_model, loaders['train'], 10, 1e-4) 
        
        model_savepath = '../original_model/' + args.DATASET + 'seed' + str(0) + 'original' + '.pt'
                
        trained_model = torch.load(model_savepath)
        
        start_time = time.time()
        all_unlearning_index, unlearning_index, remaining_index = gaussian.unlearning_request_generate(data_by_class, args.ROUND, args.REQUEST, args)
        Initial_z_by_class, Initial_Gaussian_Mean_by_class, Initial_Gaussian_Cov_by_class = gaussian.initial_gaussian(data_by_class, args)
        Gaussian_prob_by_class = gaussian.initial_gaussian_prob(Initial_z_by_class, Initial_Gaussian_Mean_by_class, Initial_Gaussian_Cov_by_class, args)

        original_model = copy.deepcopy(trained_model)
        
        remain_acc_list, forget_acc_list, test_acc_list = [], [], []
        remain_js_list, forget_js_list, test_js_list = [], [], []
        asr_list = []
        
        init_grad_model = copy.deepcopy(original_model)
        init_grad_model = train.get_loss(data_by_class, init_grad_model, args)
        end_time = time.time()
        time_init = end_time - start_time
        
        all_time = []
        for t in range(args.ROUND):
            
            print('The round is ', t)
            
            init_model = copy.deepcopy(original_model)

            size_remaining = np.sum([len(remaining_index[t][i]) for i in range(args.CLASS_COUNT)])
            size_forget = np.sum([len(all_unlearning_index[t][i]) for i in range(args.CLASS_COUNT)])
            
            if t == 0:
                update_model = copy.deepcopy(init_model)
                 
            start_time = time.time()
            
            init_model = unlearning.distribution_shift_for_one_round(init_model, data_by_class, Initial_z_by_class, Initial_Gaussian_Mean_by_class, 
                                        Initial_Gaussian_Cov_by_class, Gaussian_prob_by_class, remaining_index[t], all_unlearning_index[t], args)

            init_model.train()
            
            update_model, init_grad_model = unlearning.unlearning_for_one_round(t, init_grad_model.cuda(), 
                                        init_model.cuda(), update_model.cuda(), size_remaining, args)

            
            run_time = time.time() - start_time + time_init/args.ROUND
            
            print('The run time is ', run_time)
            
            all_time.append(run_time)
            
            print('After unlearning')
            remain_acc, forget_acc, test_acc, asr = unlearning.unlearning_test(data_by_class, update_model, remaining_index[t], 
                                                                               all_unlearning_index[t], loaders['test'], args)
            
            remain_acc_list.append(remain_acc)
            forget_acc_list.append(forget_acc)
            test_acc_list.append(test_acc)
            asr_list.append(asr)
            
            torch.cuda.empty_cache()
        
        results = np.array([remain_acc_list, forget_acc_list, test_acc_list, asr_list, remain_js_list, forget_js_list, test_js_list, all_time])

        all_results.append(results)
        df = pd.DataFrame(results.T, columns=['Remain_update', 'Forget_update', 'Test_update', 'asr', 'Remain_JS', 'Forget_JS', 'Test_JS', 'Time'])

        df.to_csv('../Results/results' + args.DATASET + 'seed' + str(seed) + 'ou' + str(args.ROUND) + str(args.REQUEST) + '.csv', index=True)
    all_results = np.array(all_results)    
    
    utils.draw_plot(all_results) 
       
 
    
if __name__ == "__main__": 
    
    
    main()