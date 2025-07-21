import torch
import os
import numpy as np
from torch.utils.data import TensorDataset
from torchvision import datasets
from torchvision.transforms import ToTensor
from torchvision import transforms 
import requests
from zipfile import ZipFile


class data_construction():
    
    def __init__(self, dataset_name, args):
        
        # load MNIST        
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
            
        # load Digit 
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
        
        # load SST2    
        elif dataset_name == 'SST':
            
            train_x = np.load("../data/SST/sst2_train_embeddings.npy")
            test_x = np.load("../data/SST/sst2_test_embeddings.npy")
            train_y = np.load("../data/SST/sst2_train_labels.npy")
            test_y = np.load("../data/SST/sst2_test_labels.npy")   
            
            self.train_data = TensorDataset(torch.Tensor(train_x), torch.Tensor(train_y).type(torch.LongTensor))
            self.test_data = TensorDataset(torch.Tensor(test_x), torch.Tensor(test_y).type(torch.LongTensor))
        
        # load Covtype     
        elif dataset_name == 'Covtype':

            train_x = np.load('../data/covtype_embedding/train_embedding_array.npy')
            train_y = np.load('../data/covtype_embedding/train_target_array.npy')
            test_x = np.load('../data/covtype_embedding/test_embedding_array.npy')
            test_y = np.load('../data/covtype_embedding/test_target_array.npy')
            self.train_data = TensorDataset(torch.Tensor(train_x), torch.Tensor(train_y).type(torch.LongTensor))
            self.test_data = TensorDataset(torch.Tensor(test_x), torch.Tensor(test_y).type(torch.LongTensor))
 
        # load Tiny_Imagenet    
        elif dataset_name == 'Tiny_Imagenet':
            
            url = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"
            data_dir = "../data/tiny-imagenet"

            if not os.path.exists(data_dir):
                os.makedirs(data_dir)

            zip_path = os.path.join(data_dir, "tiny-imagenet-200.zip")

            if not os.path.exists(zip_path):
                print("Downloading dataset...")
                response = requests.get(url)
                with open(zip_path, "wb") as f:
                    f.write(response.content)

                print("Extracting dataset...")
                with ZipFile(zip_path, 'r') as zip_ref:
                    zip_ref.extractall(data_dir)
            train_dir = os.path.join(data_dir, 'tiny-imagenet-200', 'train')

            transform = transforms.Compose([
                transforms.Resize((32, 32)),
                transforms.ToTensor(),
                transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
            ])


            dataset = datasets.ImageFolder(train_dir, transform=transform)
            
            self.train_data, self.test_data = torch.utils.data.random_split(dataset, [80000, 20000])
         
        print('Train data length: ', len(self.train_data))
        print('Test data length: ', len(self.test_data))
            
        num_classes = args.CLASS_COUNT
        self.data_by_class = {}
        for i in range(num_classes):
            self.data_by_class[i] = []
            
        if dataset_name == 'CIFAR10_Feature' or dataset_name == 'SST':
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