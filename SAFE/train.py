import torch
from torch import optim
from torch.utils.data import DataLoader
import torch.nn as nn
import config


def train(model, train_loader, Epoch, learning_rate):
    
    model.cuda()
    model.train()
    optimizer = optim.Adam(model.parameters(), lr = learning_rate, weight_decay=1e-4) 
    loss_func = nn.CrossEntropyLoss()  
    for epoch in range(Epoch):
        
        for i, (data, targets) in enumerate(train_loader):
            
            data = data.cuda() 
            targets = targets.type(torch.LongTensor).cuda()     
            output = model(data)  
            
            loss = loss_func(output, targets)
            optimizer.zero_grad()           
            
            loss.backward()    
            
            optimizer.step() 
                        
        print ('Epoch [{}/{}], Loss: {:.4f}'.format(epoch + 1, Epoch, loss.item()))
    
    return model
         
def test(trained_model, test_loader):
    
    trained_model = trained_model.cuda()
    trained_model.eval()
    total = 0
    correct = 0
    with torch.no_grad():

        for i, (x,y) in enumerate(test_loader):
                            
            x = x.cuda()
            y = y.type(torch.LongTensor)
            y = y.cuda()
            y_out = trained_model(x)
            
            _, predicted = torch.max(y_out.data, dim=1)
            
            total += y.size(0)
            correct += (predicted == y).sum().item()   

        acc = 100.0 * correct / total

    return acc


def get_loss(data_by_class, model):
    
    model.train()
    total = 0
    initial_criterion = nn.CrossEntropyLoss(reduction='sum')
    for k in range(config.CLASS_COUNT):
        class_data = data_by_class[k]
        class_loader = DataLoader(class_data, batch_size=32, shuffle=False, num_workers=3) 
        for i, (data, y) in enumerate(class_loader):       
            data = data.cuda() 
            y = y.type(torch.LongTensor)  
            y = y.cuda()   
            output = model(data)   
            
            total += y.size(0)
            
            initial_loss = initial_criterion(output, y)
            
            initial_loss.backward()

    return model