import numpy as np
import torch
import torch.nn.functional as F
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split


def entropy(p, dim=-1, keepdim=False):
    return -torch.where(p > 0, p * p.log(), p.new([0.0])).sum(dim=dim, keepdim=keepdim)


def m_entropy(p, labels, dim=-1, keepdim=False):
    log_prob = torch.where(p > 0, p.log(), torch.tensor(1e-30).to(p.device).log())
    reverse_prob = 1 - p
    log_reverse_prob = torch.where(
        p > 0, p.log(), torch.tensor(1e-30).to(p.device).log()
    )
    modified_probs = p.clone()
    modified_probs[:, labels] = reverse_prob[:, labels]
    modified_log_probs = log_reverse_prob.clone()
    modified_log_probs[:, labels] = log_prob[:, labels]
    return -torch.sum(modified_probs * modified_log_probs, dim=dim, keepdim=keepdim)


def collect_prob(data_loader, model):
    if data_loader is None:
        return torch.zeros([0, 10]), torch.zeros([0])

    prob = []
    targets = []

    model.eval()
    with torch.no_grad():
        for batch, (data, target) in enumerate(data_loader):

            data, target = data.cuda(), target.cuda()

            with torch.no_grad():
                output = model(data)
                prob.append(F.softmax(output.detach(), dim=-1).data)
                targets.append(target)

    return torch.cat(prob), torch.cat(targets)


def SVC_fit_predict(shadow_train, shadow_test, target_train, target_test):
    n_shadow_train = shadow_train.shape[0]
    n_shadow_test = shadow_test.shape[0]
    n_target_train = target_train.shape[0]
    n_target_test = target_test.shape[0]

    X_shadow = (
        torch.cat([shadow_train, shadow_test])
        .cpu()
        .numpy()
        .reshape(n_shadow_train + n_shadow_test, -1)
    )
    
    # print(X_shadow.shape)
    
    Y_shadow = np.concatenate([np.ones(n_shadow_train), np.zeros(n_shadow_test)])
    X_shadow_train, X_shadow_test, Y_shadow_train, Y_shadow_test = train_test_split(
        X_shadow, Y_shadow, test_size=0.1
    )
    clf = SVC(C=3, gamma="auto", kernel="rbf")
    clf.fit(X_shadow_train, Y_shadow_train)

    accs = []
    
    print('attacker success rate: ', clf.score(X_shadow_test, Y_shadow_test))

    if n_target_train > 0:
        X_target_train = target_train.cpu().numpy().reshape(n_target_train, -1)
        acc_train = clf.predict(X_target_train).mean()
        accs.append(acc_train)

    if n_target_test > 0:
        X_target_test = target_test.cpu().numpy().reshape(n_target_test, -1)
        acc_test = 1 - clf.predict(X_target_test).mean()
        accs.append(acc_test)

    return np.mean(accs)


def SVC_MIA(shadow_train, target_train, target_test, shadow_test, model):
    shadow_train_prob, shadow_train_labels = collect_prob(shadow_train, model)
    shadow_test_prob, shadow_test_labels = collect_prob(shadow_test, model)

    target_train_prob, target_train_labels = collect_prob(target_train, model)
    target_test_prob, target_test_labels = collect_prob(target_test, model)

    acc_prob = SVC_fit_predict(
        shadow_train_prob, shadow_test_prob, target_train_prob, target_test_prob
    )
    m = {
        "prob": acc_prob,
    }
    print(m)
    return m


def SVC_MIA_efficacy(remain_dataset, forget_dataset, test_loader, model):


        test_len = len(test_loader.dataset)
        forget_len = len(forget_dataset)
        retain_len = len(remain_dataset)

        forget_loader = torch.utils.data.DataLoader(forget_dataset, batch_size=32, shuffle=True)
        
        shadow_train = torch.utils.data.Subset(remain_dataset, list(range(test_len)))
        shadow_train_loader = torch.utils.data.DataLoader(
            shadow_train, batch_size=32, shuffle=False
        )

        mia = SVC_MIA(
            shadow_train=shadow_train_loader,
            shadow_test=test_loader,
            target_train=None,
            target_test=forget_loader,
            model=model,
        )
        
        return mia['prob']