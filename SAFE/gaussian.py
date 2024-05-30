import config
import copy
import random
import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
import torchvision.transforms as T
from torchvision.transforms import ToTensor

def unlearning_request_generate(data_by_class, round, request):
    
    index_by_class = [[i for i in range(len(data_by_class[k]))] for k in range(config.CLASS_COUNT)]

    unlearning_index = []
    remaining_index = []
    all_unlearning_index = [[] for i in range(config.CLASS_COUNT)]
    all_unlearning_index_list = []
    for t in range(round):
        
        random_integers = random.sample(range(1, request + 1), config.CLASS_COUNT - 1)
        random_integers.sort()
        random_integers = [0] + random_integers + [request]
        class_count = np.array([random_integers[i] - random_integers[i-1] for i in range(1,config.CLASS_COUNT+1)])
        unlearning_request_single_round = [random.sample(index_by_class[k], class_count[k]) for k in range(config.CLASS_COUNT)]
        index_by_class = [[i for i in index_by_class[k] if i not in unlearning_request_single_round[k]] for k in range(config.CLASS_COUNT)]
        unlearning_index.append(unlearning_request_single_round)
        remaining_index.append(index_by_class)
        for k in range(config.CLASS_COUNT):
            all_unlearning_index[k] += unlearning_request_single_round[k]  
        all_unlearning_index_current = copy.deepcopy(all_unlearning_index)   
        all_unlearning_index_list.append(all_unlearning_index_current)
               
    return all_unlearning_index_list, unlearning_index, remaining_index

def gaussian_projection(x, n_components):


    n_samples, n_features = x.shape
    random_matrix = torch.randn(n_features, n_components)
    x_projected = torch.mm(x, random_matrix)
    x_projected = x_projected - x_projected.mean(dim=0)
    cov_matrix_projected = torch.mm(x_projected.t(), x_projected) / (n_samples - 1)
    
    
    epsilon = 1e-5
    cov_matrix_projected = cov_matrix_projected + epsilon * torch.eye(cov_matrix_projected.size(0))

    eigenvalues, eigenvectors = torch.linalg.eigh(cov_matrix_projected)
    eigenvalues_matrix = torch.diag(eigenvalues).sqrt().inverse()
    whitening_matrix = torch.mm(eigenvectors, eigenvalues_matrix)
    
    z = torch.mm(x_projected, whitening_matrix)
    
    return z

def initial_gaussian(data_by_class):

    Initial_Gaussian_Mean_by_class = []
    Initial_Gaussian_Cov_by_class = []
    Initial_z_by_class = []

    for k in range(config.CLASS_COUNT):
        x_by_class  = [x[0] for x in data_by_class[k]]
        x_by_class = torch.stack(x_by_class)
        x_by_class = x_by_class.view(x_by_class.size(0), -1)     
        z = gaussian_projection(x_by_class, config.GAUSSIAN_DIMENSION)
        mean_z = torch.mean(z, axis=0)
        z_centered = z - mean_z
        cov_matrix = torch.mm(z_centered.t(), z_centered) / (len(z) - 1) 
        Initial_Gaussian_Mean_by_class.append(mean_z)
        Initial_Gaussian_Cov_by_class.append(cov_matrix)
        Initial_z_by_class.append(z)
        
    return Initial_z_by_class, Initial_Gaussian_Mean_by_class, Initial_Gaussian_Cov_by_class


def gaussian_prob(z, mean, cov):
    
    n_samples, n_features = z.shape
    
    z = z.cuda()
    mean = mean.cuda()
    cov = cov.cuda()

    det_cov = torch.det(cov)
    inv_cov = torch.inverse(cov)
    norm_const = 1.0 / ((2*torch.pi)**(n_features/2) * det_cov**0.5)
    
    z_centered = z - mean
    
    exp_term = torch.diagonal(-0.5 * z_centered @ inv_cov @ z_centered.t()).exp()
    
    probs = norm_const * exp_term
    return probs.cpu()

def initial_gaussian_prob(Initial_z_by_class, Initial_Gaussian_Mean_by_class, Initial_Gaussian_Cov_by_class):
    Gaussian_prob_by_class = []  
        
    for k in range(config.CLASS_COUNT):
        gaussian_prob_class = []
        for j in range(config.CLASS_COUNT):              
                gaussian_prob_other_class = gaussian_prob(Initial_z_by_class[k], Initial_Gaussian_Mean_by_class[j], Initial_Gaussian_Cov_by_class[j])
                gaussian_prob_class.append(np.array(gaussian_prob_other_class))
                torch.cuda.empty_cache()
        gaussian_prob_class = np.array(gaussian_prob_class)
        
        Gaussian_prob_by_class.append(gaussian_prob_class)
        
    for k in range(config.CLASS_COUNT):

        Gaussian_prob_by_class[k] = torch.from_numpy(Gaussian_prob_by_class[k]).cuda()
    
    return Gaussian_prob_by_class

def gaussian_update(mean, cov, z_length, discard_z):
    
    mean_update = (z_length*mean - discard_z.sum(dim = 0))/(z_length - len(discard_z))
    
    mean_diff = torch.unsqueeze(mean - mean_update, dim = 0)
    discard_z_centered = discard_z - mean_update

    cov = ((z_length - 1) * cov + (z_length - len(discard_z)) * torch.mm(mean_diff.t(), mean_diff) - torch.mm(discard_z_centered.t(), discard_z_centered))/(z_length - len(discard_z) - 1)
    
    return mean, cov
















