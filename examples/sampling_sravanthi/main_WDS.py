# Anaheim
import os
from os.path import join

import numdifftools as nd
import numpy as np
import h5py
from random import sample

import pandas as pd
from scipy.io import loadmat
from scipy.stats import pearsonr
from scipy.sparse.linalg import lsmr

# gradient descent algorithm with adam
from utils.utils import PROJECT_ROOT


def adam(objective, x, n_iter, alpha, beta1, beta2, eps=1e-8):
 m_ = [0.0 for _ in range(3)]
 v_ = [0.0 for _ in range(3)]

 for t in range(n_iter):
  g = nd.Gradient(objective)(x)
  for i in range(3):
    m_[i] = beta1 * m_[i] + (1.0 - beta1) * g[i]
    v_[i] = beta2 * v_[i] + (1.0 - beta2) * g[i]**2
    mhat = m_[i] / (1.0 - beta1**(t+1))
    vhat = v_[i] / (1.0 - beta2**(t+1))
    x[i] = x[i] - alpha * mhat / (np.sqrt(vhat) + eps)
  score = objective(x)
  return [x, score]
def k(xs, ys, a, b):
    return (a*(xs@ys.T)+b)**2

def m(x):
    return np.zeros_like(x)
# f = h5py.File("content/flow_vec.h5", "r")
# y = np.array(f['data'])
B = abs(np.array(h5py.File('content/B.h5')['data']))
# B2 = np.load('content/B2.npy').T

wds_name = 'l-town'
data = loadmat(f'/home/bulat/PycharmProjects/GaussianSensorPlacement/data/wntr/{wds_name}/10_{wds_name}_/processed_gnn/{wds_name}_stefania.mat')
scale = 100000
y = data['signal_edge'].squeeze() * scale
B = np.abs(data['MatrixB'].T)
virtual_edge = data['virtual_edges']


X = np.eye(len((B@B.T)[:,0]))
X = np.unique(X,axis=0)
pc_list = []
pc_ssl_list = []
pc_z_list = []
results = []

for ii in np.arange(0.4,1,0.1):

  # algorithm parameter
  rate_learning = 1e-2
  params = [1,1,1e-6]
  sigma = params[0]
  l = params[1]
  sigma_n = params[2]
  n_iter = 50
  alpha = 0.01
  beta1 = 0.8
  beta2 = 0.99

  # initialize the indices
  idx_tr = virtual_edge.nonzero()[1].reshape(-1,1)
  idx_test_ = [x for x in list(range(X.shape[0])) if x not in list(idx_tr)]
  idx_test = np.array([[int(j)] for j in idx_test_])

  # intiialize the kernel
  P = np.linalg.inv(np.eye(len((B@B.T)[:,0]))+np.diag(np.sum(abs(B)@abs(B.T),axis=1)))@(B@B.T+np.eye(len((B@B.T)[:,0])))
  P_ = P
  P_tr = P_[np.squeeze(idx_tr),:]
  P_tr = P_tr[:,np.squeeze(idx_tr)]
  P_test = P[np.squeeze(idx_test),:]
  P_test = P_test[:,np.squeeze(idx_test)]

  # initialize the data
  X_tr = np.squeeze(X[idx_tr,:])
  X_test =  np.squeeze(X[idx_test,:])
  y_tr = y[idx_tr]
  y_test = y[idx_test]
  P_full_ = P[np.squeeze(np.concatenate((idx_tr,idx_test))),:]
  P_full = P_full_[:,np.squeeze(np.concatenate((idx_tr,idx_test)))]

  for i in range(50):
    def loss_fn(params):
        a = params[0]
        b = params[1]
        sigma_n = params[2]
        Kp_tr = (a*(P_tr@X_tr@(P_tr@X_tr).T)+b)**2
        Kp_tr = Kp_tr + sigma_n * np.eye(len(Kp_tr[0]))
        return (0.5*(y_tr).T@np.linalg.pinv((Kp_tr)+sigma_n*(np.eye(len(Kp_tr[0]))))@(y_tr) + 0.5*np.log(np.linalg.det((Kp_tr)+sigma_n*(np.eye(len(Kp_tr[0]))))+1e-5) + len(Kp_tr[0])*0.5*(np.array(np.log((2*np.pi)))))[0][0]

    params_loss = adam(loss_fn, params, n_iter, alpha, beta1, beta2, eps=1e-8)
    params = params_loss[0]
    loss = params_loss[-1]

    # print(params[0], params[1], params[2])
    # num true sensors
    ii * X.shape[0]

    while ((X_tr.shape[0]) < int(ii*X.shape[0])):
      idx_tr_new = np.array(sample(list(range(X_test.shape[0])),int(1))).T


      P_idx_tr = P_tr.shape[0]+idx_tr_new
      P_idx_tr_ = np.concatenate(( np.array(range(P_tr.shape[0])), P_idx_tr.reshape((1,)) ))
      P_ = P_full
      P_tr = P_[np.squeeze(P_idx_tr_),:]
      P_tr = P_tr[:,np.squeeze(P_idx_tr_)]
      P_test = np.delete(P_test, np.squeeze(idx_tr_new), 0)
      P_test = np.delete(P_test, np.squeeze(idx_tr_new), 1)

      idx1 = np.squeeze(np.concatenate(( np.squeeze(np.array(range(P_tr.shape[0]-1))),  (P_idx_tr).reshape((1,)) )))
      idx2 = np.squeeze(np.delete(np.array(range(P_tr.shape[0]-1,P_full.shape[0])),idx_tr_new,0))

      P_full = P_full[np.squeeze(np.concatenate(( idx1, idx2 ))),:]
      P_full = P_full[:,np.squeeze(np.concatenate(( idx1, idx2 )))]

      # add new sampling locations
      X_tr = np.concatenate(( X_tr, X_test[np.squeeze(idx_tr_new),:].reshape((1,len(X_tr[0,:])))  ))
      X_test =  np.delete(X_test,idx_tr_new,0)
      y_tr = np.concatenate(( y_tr, y_test[np.squeeze(idx_tr_new),0].reshape((1,1))  ))
      y_test = np.delete(y_test,idx_tr_new,0)


  Kp_tr = k(P_tr@X_tr, P_tr@X_tr,params[0],params[1])
  Kp_tr_test = k(P_tr@X_tr, P_test@X_test,params[0],params[1])
  Kp_test = k(P_test@X_test, P_test@X_test,params[0],params[1])
  K_tr_testTK_trinv = Kp_tr_test.T@np.linalg.pinv(Kp_tr+params[2]*np.eye(len(Kp_tr[0])))
  mu_test = np.matmul(K_tr_testTK_trinv, y_tr)
  Sigma_test = Kp_test - np.matmul(K_tr_testTK_trinv, Kp_tr_test)
  pc, _ = pearsonr(np.concatenate((np.squeeze(y_tr),np.squeeze(mu_test))),np.concatenate((np.squeeze(y_tr),np.squeeze(y_test))))


  rmse = np.sqrt(np.mean((np.squeeze(y_test)-np.squeeze(mu_test))**2))
  nmse = np.mean((np.squeeze(y_test)-np.squeeze(mu_test))**2)/np.mean((np.squeeze(y_test)-np.mean(y_test))**2)

  print('percentage of labeled edges:',ii,'correlation:',pc)
  print('rmse:',rmse/scale, 'rmse:',nmse)
  pc_list.append(pc)

  phi = np.concatenate((np.zeros((len(y_tr[:,0]),len(y_test[:,0]))),np.eye(len(y_test[:,0]))))
  lambda_ = 1e-3
  A = np.concatenate(( (B.T@phi), lambda_*np.eye(len(y_test[:,0])) ))
  b = -np.concatenate(( (B.T@np.concatenate(( y_tr,np.zeros(np.shape(y_test)) )) ), np.zeros((len(y_test[:,0]),1)) ))
  f, istop, itn, normr = lsmr(A, b)[:4]
  pc_ssl, _ = pearsonr(np.concatenate((np.squeeze(y_tr),np.squeeze(f))),np.concatenate((np.squeeze(y_tr),np.squeeze(y_test))))
  pc_z, _ = pearsonr(np.concatenate((np.squeeze(y_tr),np.zeros((len(y_test[:,0]),)))),np.concatenate((np.squeeze(y_tr),np.squeeze(y_test))))


  print('SSL:',pc_ssl,'Zero-fill:',pc_z)
  pc_ssl_list.append(pc_ssl)
  pc_z_list.append(pc_z)

  print(len(pc_list))
  print(len(pc_ssl_list))
  print(len(pc_z_list))

  # save the results in a json file

  results.append( {'frac_labeled':ii, 'rmse':rmse/scale, 'nmse': nmse})



results = pd.DataFrame(results)
out_dir = join(PROJECT_ROOT,'out','logag_experiment','sravanthi')
os.makedirs(out_dir, exist_ok=True)
results.to_csv(join(out_dir,f'{wds_name}_results.json'), index=False)


