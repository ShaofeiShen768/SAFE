import torch
import torch.nn.functional as F
import random
import os
import numpy as np
import pandas as pd
from torch.utils.data import TensorDataset
import torch.nn as nn
import torchvision.transforms as T
from torchvision import datasets
from torchvision.transforms import ToTensor
from torchvision import models, transforms 
import pandas
import config

'''
Construct the dataset used in unlearning.
The dataset contains three senarios
1. some data in the training dataset are misclassified. We aim to remove such data
2. We aim to remove a imbalanced dataset from the training data
3. We aim to remove some catagories from the training data
'''


        
    
class data_construction():
    
    def __init__(self, dataset_name):
        
        # load MNIST Fashion       
        if dataset_name == 'Fashion':
            self.train_data = datasets.FashionMNIST(
                root = '../data',
                train = True,                         
                transform = ToTensor(), 
                download = True,            
            )

            self.test_data = datasets.FashionMNIST(
                root = '../data', 
                train = False, 
                transform = ToTensor()
            )
            
        # load CIFAR10       
        elif dataset_name == 'CIFAR10':
            
            transforms_cifar_train = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
            ])
            
            transforms_cifar_test = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
            ])
        
        
            self.train_data = datasets.CIFAR10(
                root = '../data',
                train = True,                         
                transform = transforms_cifar_train, 
                download = True,            
            )
            
            self.test_data = datasets.CIFAR10(
                root = '../data', 
                train = False, 
                transform = transforms_cifar_test,
                download = True,  
            )
            
        # load MNIST
        elif dataset_name == 'Digit':
            
            self.train_data = datasets.MNIST(
                root = '../data',
                train = True,                         
                transform = ToTensor(), 
                download = True,    
            )        

            self.test_data = datasets.MNIST(
                root = '../data', 
                train = False, 
                transform = ToTensor()
            )
            
        elif dataset_name == 'CIFAR10_Feature':
            
            train_x = np.load('../data/cifar10_embedding/train_embedding_array.npy')
            train_y = np.load('../data/cifar10_embedding/train_target_array.npy')
            test_x = np.load('../data/cifar10_embedding/test_embedding_array.npy')
            test_y = np.load('../data/cifar10_embedding/test_target_array.npy')
            self.train_data = TensorDataset(torch.Tensor(train_x), torch.Tensor(train_y).type(torch.LongTensor))
            self.test_data = TensorDataset(torch.Tensor(test_x), torch.Tensor(test_y).type(torch.LongTensor))
         
        print('Train data length: ', len(self.train_data))
        print('Test data length: ', len(self.test_data))
            
        num_classes = config.CLASS_COUNT
        self.data_by_class = {}
        for i in range(num_classes):
            self.data_by_class[i] = []

        if dataset_name == 'CIFAR10_Feature':
            for img, label in self.train_data:
                self.data_by_class[label.item()].append((img, label))
        else:
            for img, label in self.train_data:
                self.data_by_class[label].append((img, label))
    
    
    def construct_data(self):
               
        loaders = {
            'train' : torch.utils.data.DataLoader(self.train_data, 
                                                batch_size=32, 
                                                shuffle=True, 
                                                num_workers=3),
            
            'test'  : torch.utils.data.DataLoader(self.test_data, 
                                                batch_size=32, 
                                                shuffle=False, 
                                                num_workers=3),
        }

        return loaders