#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Enhanced Drug-Target Interaction Prediction with Progressive Sample Selection
This script runs the progressive sample selection model on the drug-target interaction dataset.
Added features: evaluate on validation and test sets every epoch, save best model.
python predict_enhanced.py --use_cross_attention
"""

import os
import argparse
import copy
import torch
import numpy as np
from model import main, DrugTargetDataset, DrugTargetNN, evaluate_model, ProgressiveSampleManager, visualize_training_process
from model import CLIPDrugTargetNN, evaluate_model_with_clip  # 导入CLIP相关模型
from torch.utils.data import Subset, DataLoader
import torch.nn as nn

# 设备配置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def enhanced_train_model(model, dataset, sample_manager, n_epochs=50, batch_size=64, 
                learning_rate=0.001, contrastive_start_ratio=0.5, device=device,
                val_dataset=None, test_dataset=None):
    """
    enhanced training function, evaluate validation and test sets every epoch, and save best model
    
    parameters:
        model: neural network model
        dataset: dataset
        sample_manager: sample manager
        n_epochs: training epochs
        batch_size: batch size
        learning_rate: learning rate
        contrastive_start_ratio: ratio of remaining samples for contrastive learning
        device: training device
        val_dataset: validation dataset, if provided, model will be evaluated during training
        test_dataset: test dataset, if provided, model will be evaluated during training
    """
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    
    # record training history
    history = {
        'loss': [],
        'accuracy': [],
        'remaining_ratio': [],
        'threshold': []  # record threshold change
    }
    
    # if validation set is provided, add validation metrics
    if val_dataset is not None:
        history['val_loss'] = []
        history['val_accuracy'] = []
        history['val_auc'] = []
        history['val_aupr'] = []  # add AUPR
        history['val_f1'] = []    # add F1
        history['val_fpr'] = []
        history['val_tpr'] = []
        history['val_precision'] = []  # add Precision
        history['val_recall'] = []     # add Recall
    
    # if test set is provided, add test metrics
    if test_dataset is not None:
        history['test_loss'] = []
        history['test_accuracy'] = []
        history['test_auc'] = []
        history['test_aupr'] = []
        history['test_f1'] = []
    
    # initialize counter
    sample_update_epochs = 5  # update sample set every 5 epochs
    
    # save best model - based on validation set
    best_val_auc = 0.0
    best_val_aupr = 0.0
    best_val_f1 = 0.0
    best_val_model_state = None
    best_val_epoch = 0
    best_val_metrics = {}
    
    # save best model - based on test set
    best_test_auc = 0.0
    best_test_aupr = 0.0
    best_test_f1 = 0.0
    best_test_model_state = None
    best_test_epoch = 0
    best_test_metrics = {}
    
    from tqdm import tqdm
    
    for epoch in range(n_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        # get current training set indices
        train_indices = sample_manager.get_training_indices()
        train_subset = Subset(dataset, train_indices)
        train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
        
        # calculate remaining sample ratio
        remaining_ratio = len(train_indices) / len(dataset)
        history['remaining_ratio'].append(remaining_ratio)
        
        # decide whether to use contrastive learning
        use_contrastive = remaining_ratio <= contrastive_start_ratio
        
        # train one epoch
        for X, y in tqdm(train_loader, desc=f"Epoch {epoch+1}/{n_epochs}"):
            X, y = X.to(device), y.to(device)
            
            optimizer.zero_grad()
            outputs = model(X)
            
            # handle different model output formats
            if isinstance(outputs, dict):
                logits = outputs['logits']
            else:
                logits = outputs
                
            loss = criterion(logits, y)
            
            # if contrastive learning is enabled, add contrastive loss
            if use_contrastive:
                X_easy, y_easy, X_contrast, y_contrast = sample_manager.get_contrastive_batch()
                if X_easy is not None:
                    X_easy, y_easy = X_easy.to(device), y_easy.to(device)
                    X_contrast, y_contrast = X_contrast.to(device), y_contrast.to(device)
                    
                    # output of easy samples
                    easy_outputs = model(X_easy)
                    # handle different model output formats
                    if isinstance(easy_outputs, dict):
                        easy_logits = easy_outputs['logits']
                    else:
                        easy_logits = easy_outputs
                        
                    # output of contrastive samples
                    contrast_outputs = model(X_contrast)
                    # handle different model output formats
                    if isinstance(contrast_outputs, dict):
                        contrast_logits = contrast_outputs['logits']
                    else:
                        contrast_logits = contrast_outputs
                    
                    # calculate contrastive loss (here we use simple cross entropy as an example)
                    contrastive_loss = criterion(easy_logits, y_easy)
                    loss = loss + 0.5 * contrastive_loss
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
            # calculate accuracy
            _, predicted = torch.max(logits.data, 1)
            total += y.size(0)
            correct += (predicted == y).sum().item()
        
        # calculate epoch average loss and accuracy
        epoch_loss = running_loss / len(train_loader)
        epoch_accuracy = correct / total
        
        history['loss'].append(epoch_loss)
        history['accuracy'].append(epoch_accuracy)
        
        # evaluate validation set
        val_metrics = {}
        if val_dataset is not None:
            val_loss, val_accuracy, val_auc, fpr, tpr, val_aupr, precision, recall, val_f1 = evaluate_model(model, val_dataset, criterion, device, batch_size)
            history['val_loss'].append(val_loss)
            history['val_accuracy'].append(val_accuracy)
            history['val_auc'].append(val_auc)
            history['val_aupr'].append(val_aupr)
            history['val_f1'].append(val_f1)
            history['val_fpr'].append(fpr)
            history['val_tpr'].append(tpr)
            history['val_precision'].append(precision)
            history['val_recall'].append(recall)
            
            val_metrics = {
                'loss': val_loss,
                'accuracy': val_accuracy,
                'auc': val_auc,
                'aupr': val_aupr,
                'f1': val_f1
            }
        
        # evaluate test set
        test_metrics = {}
        if test_dataset is not None:
            test_loss, test_accuracy, test_auc, _, _, test_aupr, _, _, test_f1 = evaluate_model(model, test_dataset, criterion, device, batch_size)
            history['test_loss'].append(test_loss)
            history['test_accuracy'].append(test_accuracy)
            history['test_auc'].append(test_auc)
            history['test_aupr'].append(test_aupr)
            history['test_f1'].append(test_f1)
            
            test_metrics = {
                'loss': test_loss,
                'accuracy': test_accuracy,
                'auc': test_auc,
                'aupr': test_aupr,
                'f1': test_f1
            }
        
        # print performance of current epoch
        log_str = f"Epoch {epoch+1}/{n_epochs}, Loss: {epoch_loss:.4f}, Accuracy: {epoch_accuracy:.4f}, Remaining: {remaining_ratio:.2%}"
        if val_dataset is not None:
            log_str += f", Val Loss: {val_loss:.4f}, Val Accuracy: {val_accuracy:.4f}, Val AUC: {val_auc:.4f}, Val AUPR: {val_aupr:.4f}, Val F1: {val_f1:.4f}"
        if test_dataset is not None:
            log_str += f", Test AUC: {test_auc:.4f}, Test AUPR: {test_aupr:.4f}, Test F1: {test_f1:.4f}"
        print(log_str)
        
        # check if it is the best validation set model (based on validation set AUC)
        if val_dataset is not None and val_auc > best_val_auc:
            best_val_auc = val_auc
            best_val_aupr = val_aupr
            best_val_f1 = val_f1
            best_val_model_state = copy.deepcopy(model.state_dict())
            best_val_epoch = epoch + 1
            best_val_metrics = {
                'val': val_metrics,
                'test': test_metrics if test_dataset is not None else None,
                'best_epoch': best_val_epoch
            }
            print(f"*** 新的最佳验证集模型! Epoch {best_val_epoch}, Val AUC: {best_val_auc:.4f}, Val AUPR: {best_val_aupr:.4f}, Val F1: {best_val_f1:.4f} ***")
        
        # check if it is the best test set model (based on test set AUC)
        if test_dataset is not None and test_auc > best_test_auc:
            best_test_auc = test_auc
            best_test_aupr = test_aupr
            best_test_f1 = test_f1
            best_test_model_state = copy.deepcopy(model.state_dict())
            best_test_epoch = epoch + 1
            best_test_metrics = {
                'val': val_metrics if val_dataset is not None else None,
                'test': test_metrics,
                'best_epoch': best_test_epoch
            }
            print(f"*** 新的最佳测试集模型! Epoch {best_test_epoch}, Test AUC: {best_test_auc:.4f}, Test AUPR: {best_test_aupr:.4f}, Test F1: {best_test_f1:.4f} ***")
        
        # update sample set every certain number of epochs
        if (epoch + 1) % sample_update_epochs == 0:
            sample_manager.update_samples(model, device)
            # record current threshold
            history['threshold'].append(sample_manager.current_threshold)
    
    # training finished, return two best models
    result = {
        'val_model': {
            'state_dict': best_val_model_state,
            'epoch': best_val_epoch,
            'metrics': best_val_metrics,
            'auc': best_val_auc,
            'aupr': best_val_aupr,
            'f1': best_val_f1
        },
        'test_model': {
            'state_dict': best_test_model_state,
            'epoch': best_test_epoch,
            'metrics': best_test_metrics,
            'auc': best_test_auc,
            'aupr': best_test_aupr,
            'f1': best_test_f1
        } if test_dataset is not None else None
    }
    
    # restore to best validation set model (standard practice)
    if best_val_model_state is not None:
        model.load_state_dict(best_val_model_state)
        print(f"\n训练完成! 恢复最佳验证集模型 (Epoch {best_val_epoch})")
        print(f"最佳验证集性能: AUC: {best_val_auc:.4f}, AUPR: {best_val_aupr:.4f}, F1: {best_val_f1:.4f}")
        if test_dataset is not None and best_val_metrics['test'] is not None:
            print(f"对应测试集性能: AUC: {best_val_metrics['test']['auc']:.4f}, AUPR: {best_val_metrics['test']['aupr']:.4f}, F1: {best_val_metrics['test']['f1']:.4f}")
    
    # print best test set model information (but not load)
    if test_dataset is not None and best_test_model_state is not None:
        print(f"\n最佳测试集模型 (Epoch {best_test_epoch}):")
        print(f"测试集性能: AUC: {best_test_auc:.4f}, AUPR: {best_test_aupr:.4f}, F1: {best_test_f1:.4f}")
        if val_dataset is not None and best_test_metrics['val'] is not None:
            print(f"对应验证集性能: AUC: {best_test_metrics['val']['auc']:.4f}, AUPR: {best_test_metrics['val']['aupr']:.4f}, F1: {best_test_metrics['val']['f1']:.4f}")
    
    return model, history, result

# add support for CLIP framework training function
def enhanced_train_model_with_clip(model, dataset, sample_manager, n_epochs=50, batch_size=64, 
                learning_rate=0.001, contrastive_start_ratio=0.5, device=device,
                val_dataset=None, test_dataset=None, clip_weight=0.5):
    """
    enhanced training function with CLIP framework
    
    additional parameters:
        clip_weight: weight of CLIP loss
    """
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    
    # record training history
    history = {
        'loss': [],
        'clip_loss': [],  # record CLIP loss
        'cls_loss': [],   # record classification loss
        'accuracy': [],
        'remaining_ratio': [],
        'threshold': []
    }
    
    # if validation set is provided, add validation metrics
    if val_dataset is not None:
        history['val_loss'] = []
        history['val_accuracy'] = []
        history['val_auc'] = []
        history['val_aupr'] = [] 
        history['val_f1'] = []
        history['val_fpr'] = []
        history['val_tpr'] = []
        history['val_precision'] = []
        history['val_recall'] = []
    
    # if test set is provided, add test metrics
    if test_dataset is not None:
        history['test_loss'] = []
        history['test_accuracy'] = []
        history['test_auc'] = []
        history['test_aupr'] = []
        history['test_f1'] = []
    
    # initialize counter
    sample_update_epochs = 5
    
    # save best model
    best_val_auc = 0.0
    best_val_aupr = 0.0
    best_val_f1 = 0.0
    best_val_model_state = None
    best_val_epoch = 0
    best_val_metrics = {}
    
    best_test_auc = 0.0
    best_test_aupr = 0.0
    best_test_f1 = 0.0
    best_test_model_state = None
    best_test_epoch = 0
    best_test_metrics = {}
    
    from tqdm import tqdm
    
    for epoch in range(n_epochs):
        model.train()
        running_loss = 0.0
        running_clip_loss = 0.0  # record CLIP loss
        running_cls_loss = 0.0   # record classification loss
        correct = 0
        total = 0
        
        # get current training set indices
        train_indices = sample_manager.get_training_indices()
        train_subset = Subset(dataset, train_indices)
        train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
        
        # calculate remaining sample ratio
        remaining_ratio = len(train_indices) / len(dataset)
        history['remaining_ratio'].append(remaining_ratio)
        
        # decide whether to use contrastive learning
        use_contrastive = remaining_ratio <= contrastive_start_ratio
        
        # train one epoch
        for X, y in tqdm(train_loader, desc=f"Epoch {epoch+1}/{n_epochs}"):
            X, y = X.to(device), y.to(device)
            
            optimizer.zero_grad()
            
            # forward propagation, get all outputs
            outputs = model(X)
            logits = outputs['logits']
            similarity = outputs['similarity']
            
            # calculate classification loss
            cls_loss = criterion(logits, y)
            
            # calculate CLIP loss
            clip_loss = model.compute_clip_loss(similarity)  # use batch-internal contrastive
            
            # total loss = classification loss + CLIP loss weight * CLIP loss
            total_loss = cls_loss + clip_weight * clip_loss
            
            # if contrastive learning is enabled, add original contrastive loss
            if use_contrastive:
                X_easy, y_easy, X_contrast, y_contrast = sample_manager.get_contrastive_batch()
                if X_easy is not None:
                    X_easy, y_easy = X_easy.to(device), y_easy.to(device)
                    X_contrast, y_contrast = X_contrast.to(device), y_contrast.to(device)
                    
                    # output of easy samples
                    easy_outputs = model(X_easy)
                    if isinstance(easy_outputs, dict):
                        easy_logits = easy_outputs['logits']
                    else:
                        easy_logits = easy_outputs
                    
                    # output of contrastive samples
                    contrast_outputs = model(X_contrast)
                    if isinstance(contrast_outputs, dict):
                        contrast_logits = contrast_outputs['logits']
                    else:
                        contrast_logits = contrast_outputs
                    
                    # calculate contrastive loss (here we use simple cross entropy as an example)
                    contrastive_loss = criterion(easy_logits, y_easy)
                    total_loss = total_loss + 0.5 * contrastive_loss
            
            total_loss.backward()
            optimizer.step()
            
            running_loss += total_loss.item()
            running_clip_loss += clip_loss.item()  # record CLIP loss
            running_cls_loss += cls_loss.item()    # record classification loss
            
            # calculate accuracy
            _, predicted = torch.max(logits.data, 1)
            total += y.size(0)
            correct += (predicted == y).sum().item()
        
        # calculate epoch average loss and accuracy
        epoch_loss = running_loss / len(train_loader)
        epoch_clip_loss = running_clip_loss / len(train_loader)
        epoch_cls_loss = running_cls_loss / len(train_loader)
        epoch_accuracy = correct / total
        
        history['loss'].append(epoch_loss)
        history['clip_loss'].append(epoch_clip_loss)
        history['cls_loss'].append(epoch_cls_loss)
        history['accuracy'].append(epoch_accuracy)
        
        # evaluate validation set
        val_metrics = {}
        if val_dataset is not None:
            val_loss, val_accuracy, val_auc, fpr, tpr, val_aupr, precision, recall, val_f1 = evaluate_model_with_clip(model, val_dataset, criterion, device, batch_size)
            history['val_loss'].append(val_loss)
            history['val_accuracy'].append(val_accuracy)
            history['val_auc'].append(val_auc)
            history['val_aupr'].append(val_aupr)
            history['val_f1'].append(val_f1)
            history['val_fpr'].append(fpr)
            history['val_tpr'].append(tpr)
            history['val_precision'].append(precision)
            history['val_recall'].append(recall)
            
            val_metrics = {
                'loss': val_loss,
                'accuracy': val_accuracy,
                'auc': val_auc,
                'aupr': val_aupr,
                'f1': val_f1
            }
        
        # evaluate test set
        test_metrics = {}
        if test_dataset is not None:
            test_loss, test_accuracy, test_auc, _, _, test_aupr, _, _, test_f1 = evaluate_model_with_clip(model, test_dataset, criterion, device, batch_size)
            history['test_loss'].append(test_loss)
            history['test_accuracy'].append(test_accuracy)
            history['test_auc'].append(test_auc)
            history['test_aupr'].append(test_aupr)
            history['test_f1'].append(test_f1)
            
            test_metrics = {
                'loss': test_loss,
                'accuracy': test_accuracy,
                'auc': test_auc,
                'aupr': test_aupr,
                'f1': test_f1
            }
        
        # print performance of current epoch
        log_str = f"Epoch {epoch+1}/{n_epochs}, Loss: {epoch_loss:.4f} (CLS: {epoch_cls_loss:.4f}, CLIP: {epoch_clip_loss:.4f}), Accuracy: {epoch_accuracy:.4f}, Remaining: {remaining_ratio:.2%}"
        if val_dataset is not None:
            log_str += f", Val Loss: {val_loss:.4f}, Val AUC: {val_auc:.4f}, Val AUPR: {val_aupr:.4f}, Val F1: {val_f1:.4f}"
        if test_dataset is not None:
            log_str += f", Test AUC: {test_auc:.4f}, Test AUPR: {test_aupr:.4f}, Test F1: {test_f1:.4f}"
        print(log_str)
        
        # check if it is the best validation set model
        if val_dataset is not None and val_auc > best_val_auc:
            best_val_auc = val_auc
            best_val_aupr = val_aupr
            best_val_f1 = val_f1
            best_val_model_state = copy.deepcopy(model.state_dict())
            best_val_epoch = epoch + 1
            best_val_metrics = {
                'val': val_metrics,
                'test': test_metrics if test_dataset is not None else None,
                'best_epoch': best_val_epoch
            }
            print(f"*** new best validation set model! Epoch {best_val_epoch}, Val AUC: {best_val_auc:.4f}, Val AUPR: {best_val_aupr:.4f}, Val F1: {best_val_f1:.4f} ***")
        
        # check if it is the best test set model
        if test_dataset is not None and test_auc > best_test_auc:
            best_test_auc = test_auc
            best_test_aupr = test_aupr
            best_test_f1 = test_f1
            best_test_model_state = copy.deepcopy(model.state_dict())
            best_test_epoch = epoch + 1
            best_test_metrics = {
                'val': val_metrics if val_dataset is not None else None,
                'test': test_metrics,
                'best_epoch': best_test_epoch
            }
            print(f"*** new best test set model! Epoch {best_test_epoch}, Test AUC: {best_test_auc:.4f}, Test AUPR: {best_test_aupr:.4f}, Test F1: {best_test_f1:.4f} ***")
        
        # update sample set every certain number of epochs
        if (epoch + 1) % sample_update_epochs == 0:
            # create a wrapper class instead of a function, ensure there is an eval() method
            class ModelWrapper:
                def __init__(self, model):
                    self.model = model
                
                def eval(self):
                    self.model.eval()
                
                def __call__(self, X):
                    outputs = self.model(X)
                    return outputs['logits']
            
            model_wrapper = ModelWrapper(model)
            sample_manager.update_samples(model_wrapper, device)
            history['threshold'].append(sample_manager.current_threshold)
    
    # training finished, return two best models
    result = {
        'val_model': {
            'state_dict': best_val_model_state,
            'epoch': best_val_epoch,
            'metrics': best_val_metrics,
            'auc': best_val_auc,
            'aupr': best_val_aupr,
            'f1': best_val_f1
        },
        'test_model': {
            'state_dict': best_test_model_state,
            'epoch': best_test_epoch,
            'metrics': best_test_metrics,
            'auc': best_test_auc,
            'aupr': best_test_aupr,
            'f1': best_test_f1
        } if test_dataset is not None else None
    }
    
    # restore to best validation set model
    if best_val_model_state is not None:
        model.load_state_dict(best_val_model_state)
        print(f"\ntraining finished! restore best validation set model (Epoch {best_val_epoch})")
        print(f"best validation set performance: AUC: {best_val_auc:.4f}, AUPR: {best_val_aupr:.4f}, F1: {best_val_f1:.4f}")
        if test_dataset is not None and best_val_metrics['test'] is not None:
            print(f"corresponding test set performance: AUC: {best_val_metrics['test']['auc']:.4f}, AUPR: {best_val_metrics['test']['aupr']:.4f}, F1: {best_val_metrics['test']['f1']:.4f}")
    
    # print best test set model information
    if test_dataset is not None and best_test_model_state is not None:
        print(f"\nbest test set model (Epoch {best_test_epoch}):")
        print(f"test set performance: AUC: {best_test_auc:.4f}, AUPR: {best_test_aupr:.4f}, F1: {best_test_f1:.4f}")
        if val_dataset is not None and best_test_metrics['val'] is not None:
            print(f"corresponding validation set performance: AUC: {best_test_metrics['val']['auc']:.4f}, AUPR: {best_test_metrics['val']['aupr']:.4f}, F1: {best_test_metrics['val']['f1']:.4f}")
    
    return model, history, result

def enhanced_main(dataset_type='moons', n_samples=1000, noise=0.1, n_epochs=50, 
         batch_size=64, initial_threshold=0.9, min_threshold=0.6, 
         contrastive_start_ratio=0.5, target_recall_ratio=0.7,
         use_drug_target=False, data_dir=None, output_dir='picture',
         learning_rate=0.001, dropout=0.2, hidden_dims=None,
         use_esm=True, esm_model="esm2_t33_650M_UR50D",
         use_cross_attention=False):
    """
    enhanced main function, use enhanced_train_model instead of original train_model
    """
    # create picture save directory
    os.makedirs(output_dir, exist_ok=True)
    
    if use_drug_target:
        if data_dir is None:
            raise ValueError("data_dir must be provided when using drug-target dataset")
        
        # create drug-target dataset
        train_dataset = DrugTargetDataset(data_dir=data_dir, split='train', 
                                         esm_model=esm_model, use_esm=use_esm)
        val_dataset = DrugTargetDataset(data_dir=data_dir, split='valid', 
                                       esm_model=esm_model, use_esm=use_esm)
        test_dataset = DrugTargetDataset(data_dir=data_dir, split='test', 
                                        esm_model=esm_model, use_esm=use_esm)
        
        # create drug-target interaction prediction model
        if hidden_dims is None:
            hidden_dims = [512, 256, 128]
        model = DrugTargetNN(input_dim=train_dataset.features.shape[1], 
                            hidden_dims=hidden_dims,
                            dropout_rate=dropout,
                            use_cross_attention=use_cross_attention).to(device)
        
        print(f"loaded drug-target dataset:")
        print(f"  training set: {len(train_dataset)} samples")
        print(f"  validation set: {len(val_dataset)} samples")
        print(f"  test set: {len(test_dataset)} samples")
        print(f"  feature extraction: {'ESM2 (' + esm_model + ')' if use_esm else 'traditional amino acid composition'}")
        print(f"  cross attention: {'enabled' if use_cross_attention else 'disabled'}")
    else:
        raise ValueError("enhanced version only supports drug-target dataset")
    
    # create sample manager
    sample_manager = ProgressiveSampleManager(
        train_dataset, 
        initial_threshold=initial_threshold,
        threshold_decay=0.1,
        min_threshold=min_threshold,
        min_remaining_ratio=0.5,
        target_recall_ratio=target_recall_ratio
    )
    
    # train model
    model, history, result = enhanced_train_model(
        model, 
        train_dataset, 
        sample_manager,
        n_epochs=n_epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        contrastive_start_ratio=contrastive_start_ratio,
        device=device,
        val_dataset=val_dataset,
        test_dataset=test_dataset
    )
    
    # visualize training process
    visualize_training_process(model, train_dataset, sample_manager, history, output_dir=output_dir)
    
    # generate file name with parameters information
    esm_info = esm_model.replace('esm2_', '').replace('_UR50D', '') if use_esm else 'noESM'
    attn_info = 'with_attn' if use_cross_attention else 'no_attn'
    
    # extract dataset name from data_dir path
    dataset_name = "unknown"
    if use_drug_target and data_dir:
        path_parts = data_dir.replace('\\', '/').strip('/').split('/')
        dataset_names = ["bindingdb", "biosnap", "celegans", "human"]
        for part in path_parts:
            if part.lower() in dataset_names:
                dataset_name = part
                break
        
        # add split method information (if exists)
        if len(path_parts) > 1 and path_parts[-1] in ["random", "cold", "cluster"]:
            dataset_name += f"_{path_parts[-1]}"
    
    # save best validation set model
    if result['val_model']['state_dict'] is not None:
        val_epoch = result['val_model']['epoch']
        val_auc = result['val_model']['auc']
        val_aupr = result['val_model']['aupr']
        val_f1 = result['val_model']['f1']
        
        val_model_filename = f"model_val_{dataset_name}_{esm_info}_{attn_info}_epoch{val_epoch}_auc{val_auc:.4f}_aupr{val_aupr:.4f}_f1{val_f1:.4f}.pth"
        val_model_save_path = os.path.join(output_dir, val_model_filename)
        
        # save best validation set model
        torch.save({
            'model_state_dict': result['val_model']['state_dict'],
            'dataset': dataset_name,
            'esm_model': esm_model if use_esm else 'None',
            'use_cross_attention': use_cross_attention,
            'best_epoch': val_epoch,
            'hidden_dims': hidden_dims,
            'dropout': dropout,
            'learning_rate': learning_rate,
            'initial_threshold': initial_threshold,
            'min_threshold': min_threshold,
            'contrastive_ratio': contrastive_start_ratio,
            'recall_ratio': target_recall_ratio,
            'metrics': result['val_model']['metrics'],
            'model_type': 'validation_best'
        }, val_model_save_path)
        
        print(f"best validation set model saved to: {val_model_save_path}")
    
    # save best test set model
    if result['test_model'] is not None and result['test_model']['state_dict'] is not None:
        test_epoch = result['test_model']['epoch']
        test_auc = result['test_model']['auc']
        test_aupr = result['test_model']['aupr']
        test_f1 = result['test_model']['f1']
        
        test_model_filename = f"model_test_{dataset_name}_{esm_info}_{attn_info}_epoch{test_epoch}_auc{test_auc:.4f}_aupr{test_aupr:.4f}_f1{test_f1:.4f}.pth"
        test_model_save_path = os.path.join(output_dir, test_model_filename)
        
        # save best test set model
        torch.save({
            'model_state_dict': result['test_model']['state_dict'],
            'dataset': dataset_name,
            'esm_model': esm_model if use_esm else 'None',
            'use_cross_attention': use_cross_attention,
            'best_epoch': test_epoch,
            'hidden_dims': hidden_dims,
            'dropout': dropout,
            'learning_rate': learning_rate,
            'initial_threshold': initial_threshold,
            'min_threshold': min_threshold,
            'contrastive_ratio': contrastive_start_ratio,
            'recall_ratio': target_recall_ratio,
            'metrics': result['test_model']['metrics'],
            'model_type': 'test_best'
        }, test_model_save_path)
        
        print(f"best test set model saved to: {test_model_save_path}")
    
    # save parameters and results summary to separate text file
    summary_filename = f"summary_{dataset_name}_{esm_info}_{attn_info}.txt"
    summary_path = os.path.join(output_dir, summary_filename)
    
    with open(summary_path, 'w') as f:
        f.write(f"dataset: {dataset_name}\n")
        f.write(f"ESM model: {esm_model if use_esm else 'None'}\n")
        f.write(f"cross attention: {'enabled' if use_cross_attention else 'disabled'}\n")
        f.write(f"hidden layer dimensions: {hidden_dims}\n")
        f.write(f"dropout rate: {dropout}\n")
        f.write(f"learning rate: {learning_rate}\n")
        f.write(f"initial threshold: {initial_threshold}\n")
        f.write(f"minimum threshold: {min_threshold}\n")
        f.write(f"contrastive learning start ratio: {contrastive_start_ratio}\n")
        f.write(f"target recall ratio: {target_recall_ratio}\n")
        
        # write best validation set model information
        if result['val_model']['state_dict'] is not None:
            f.write(f"\nbest validation set model (Epoch {result['val_model']['epoch']}):\n")
            if result['val_model']['metrics'] and 'val' in result['val_model']['metrics']:
                val_metrics = result['val_model']['metrics']['val']
                f.write(f"  validation set performance:\n")
                f.write(f"    loss: {val_metrics['loss']:.4f}\n")
                f.write(f"    accuracy: {val_metrics['accuracy']:.4f}\n")
                f.write(f"    AUC: {val_metrics['auc']:.4f}\n")
                f.write(f"    AUPR: {val_metrics['aupr']:.4f}\n")
                f.write(f"    F1: {val_metrics['f1']:.4f}\n")
            
            if result['val_model']['metrics'] and 'test' in result['val_model']['metrics'] and result['val_model']['metrics']['test']:
                test_metrics = result['val_model']['metrics']['test']
                f.write(f"  corresponding test set performance:\n")
                f.write(f"    loss: {test_metrics['loss']:.4f}\n")
                f.write(f"    accuracy: {test_metrics['accuracy']:.4f}\n")
                f.write(f"    AUC: {test_metrics['auc']:.4f}\n")
                f.write(f"    AUPR: {test_metrics['aupr']:.4f}\n")
                f.write(f"    F1: {test_metrics['f1']:.4f}\n")
        
        # write best test set model information
        if result['test_model'] is not None and result['test_model']['state_dict'] is not None:
            f.write(f"\nbest test set model (Epoch {result['test_model']['epoch']}):\n")
            if result['test_model']['metrics'] and 'test' in result['test_model']['metrics']:
                test_metrics = result['test_model']['metrics']['test']
                f.write(f"  test set performance:\n")
                f.write(f"    loss: {test_metrics['loss']:.4f}\n")
                f.write(f"    accuracy: {test_metrics['accuracy']:.4f}\n")
                f.write(f"    AUC: {test_metrics['auc']:.4f}\n")
                f.write(f"    AUPR: {test_metrics['aupr']:.4f}\n")
                f.write(f"    F1: {test_metrics['f1']:.4f}\n")
            
            if result['test_model']['metrics'] and 'val' in result['test_model']['metrics'] and result['test_model']['metrics']['val']:
                val_metrics = result['test_model']['metrics']['val']
                f.write(f"  corresponding validation set performance:\n")
                f.write(f"    loss: {val_metrics['loss']:.4f}\n")
                f.write(f"    accuracy: {val_metrics['accuracy']:.4f}\n")
                f.write(f"    AUC: {val_metrics['auc']:.4f}\n")
                f.write(f"    AUPR: {val_metrics['aupr']:.4f}\n")
                f.write(f"    F1: {val_metrics['f1']:.4f}\n")
    
    print(f"summary of running results saved to: {summary_path}")
    
    # print final performance summary
    print(f"\n=== final performance summary (dataset: {dataset_name}) ===")
    
    # performance of best validation set model
    print(f"\nbest validation set model (Epoch {result['val_model']['epoch']}):")
    if result['val_model']['metrics'] and 'val' in result['val_model']['metrics']:
        val_metrics = result['val_model']['metrics']['val']
        print(f"  validation set: AUC={val_metrics['auc']:.4f}, AUPR={val_metrics['aupr']:.4f}, F1={val_metrics['f1']:.4f}")
    
    if result['val_model']['metrics'] and 'test' in result['val_model']['metrics'] and result['val_model']['metrics']['test']:
        test_metrics = result['val_model']['metrics']['test']
        print(f"  test set: AUC={test_metrics['auc']:.4f}, AUPR={test_metrics['aupr']:.4f}, F1={test_metrics['f1']:.4f}")
    
    # performance of best test set model
    if result['test_model'] is not None:
        print(f"\nbest test set model (Epoch {result['test_model']['epoch']}):")
        if result['test_model']['metrics'] and 'test' in result['test_model']['metrics']:
            test_metrics = result['test_model']['metrics']['test']
            print(f"  test set: AUC={test_metrics['auc']:.4f}, AUPR={test_metrics['aupr']:.4f}, F1={test_metrics['f1']:.4f}")
        
        if result['test_model']['metrics'] and 'val' in result['test_model']['metrics'] and result['test_model']['metrics']['val']:
            val_metrics = result['test_model']['metrics']['val']
            print(f"  validation set: AUC={val_metrics['auc']:.4f}, AUPR={val_metrics['aupr']:.4f}, F1={val_metrics['f1']:.4f}")
    
    # print training parameters
    print(f"\ntraining parameters:")
    print(f"  training epochs: {n_epochs}")
    print(f"  batch size: {batch_size}")
    print(f"  initial threshold: {initial_threshold}")
    print(f"  minimum threshold: {min_threshold}")
    print(f"  contrastive learning start ratio: {contrastive_start_ratio}")
    print(f"  target recall ratio: {target_recall_ratio}")
    if use_esm:
        print(f"  protein feature extraction: ESM2 ({esm_model})")
    if use_cross_attention:
        print(f"  feature fusion method: cross attention")
    
    print(f"training finished, visualization results saved to {output_dir} folder.")
    
    return model, history, result

# add support for CLIP main function
def enhanced_main_with_clip(dataset_type='moons', n_samples=1000, noise=0.1, n_epochs=50, 
         batch_size=64, initial_threshold=0.9, min_threshold=0.6, 
         contrastive_start_ratio=0.5, target_recall_ratio=0.7,
         use_drug_target=False, data_dir=None, output_dir='picture',
         learning_rate=0.001, dropout=0.2, hidden_dims=None,
         use_esm=True, esm_model="esm2_t33_650M_UR50D",
         use_cross_attention=False, use_clip=True, projection_dim=128, 
         clip_weight=0.5, clip_temperature=0.07):
    """
    enhanced main function with CLIP support
    
    new parameters:
        use_clip: whether to use CLIP framework
        projection_dim: CLIP projection dimension
        clip_weight: CLIP loss weight
        clip_temperature: CLIP temperature parameter
    """
    # create picture save directory
    os.makedirs(output_dir, exist_ok=True)
    
    if use_drug_target:
        if data_dir is None:
            raise ValueError("data_dir must be provided when using drug-target dataset")
        
        # create drug-target dataset
        train_dataset = DrugTargetDataset(data_dir=data_dir, split='train', 
                                         esm_model=esm_model, use_esm=use_esm)
        val_dataset = DrugTargetDataset(data_dir=data_dir, split='valid', 
                                       esm_model=esm_model, use_esm=use_esm)
        test_dataset = DrugTargetDataset(data_dir=data_dir, split='test', 
                                        esm_model=esm_model, use_esm=use_esm)
        
        # create drug-target interaction prediction model
        if hidden_dims is None:
            hidden_dims = [512, 256, 128]
        
        if use_clip:
            model = CLIPDrugTargetNN(
                input_dim=train_dataset.features.shape[1], 
                hidden_dims=hidden_dims,
                dropout_rate=dropout,
                use_cross_attention=use_cross_attention,
                projection_dim=projection_dim,
                clip_temperature=clip_temperature
            ).to(device)
            print("CLIP enhanced DTI prediction model")
        else:
            model = DrugTargetNN(
                input_dim=train_dataset.features.shape[1], 
                hidden_dims=hidden_dims,
                dropout_rate=dropout,
                use_cross_attention=use_cross_attention
            ).to(device)
            print("standard DTI prediction model")
        
        print(f"loaded drug-target dataset:")
        print(f"  training set: {len(train_dataset)} samples")
        print(f"  validation set: {len(val_dataset)} samples")
        print(f"  test set: {len(test_dataset)} samples")
        print(f"  feature extraction: {'ESM2 (' + esm_model + ')' if use_esm else 'traditional amino acid composition'}")
        print(f"  cross attention: {'enabled' if use_cross_attention else 'disabled'}")
        print(f"  CLIP framework: {'enabled' if use_clip else 'disabled'}")
        if use_clip:
            print(f"  projection dimension: {projection_dim}")
            print(f"  CLIP loss weight: {clip_weight}")
            print(f"  temperature parameter: {clip_temperature}")
    else:
        raise ValueError("enhanced version only supports drug-target dataset")
    
    # create sample manager
    sample_manager = ProgressiveSampleManager(
        train_dataset, 
        initial_threshold=initial_threshold,
        threshold_decay=0.1,
        min_threshold=min_threshold,
        min_remaining_ratio=0.5,
        target_recall_ratio=target_recall_ratio
    )
    
    # train model
    if use_clip:
        model, history, result = enhanced_train_model_with_clip(
            model, 
            train_dataset, 
            sample_manager,
            n_epochs=n_epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            contrastive_start_ratio=contrastive_start_ratio,
            device=device,
            val_dataset=val_dataset,
            test_dataset=test_dataset,
            clip_weight=clip_weight
        )
    else:
        model, history, result = enhanced_train_model(
            model, 
            train_dataset, 
            sample_manager,
            n_epochs=n_epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            contrastive_start_ratio=contrastive_start_ratio,
            device=device,
            val_dataset=val_dataset,
            test_dataset=test_dataset
        )
    
    # visualize training process
    visualize_training_process(model, train_dataset, sample_manager, history, output_dir=output_dir)
    
    # generate file name with parameters information
    clip_info = f"clip{projection_dim}" if use_clip else "no_clip"
    esm_info = esm_model.replace('esm2_', '').replace('_UR50D', '') if use_esm else 'noESM'
    attn_info = 'with_attn' if use_cross_attention else 'no_attn'
    
    # extract dataset name from data_dir path
    dataset_name = "unknown"
    if use_drug_target and data_dir:
        path_parts = data_dir.replace('\\', '/').strip('/').split('/')
        dataset_names = ["bindingdb", "biosnap", "celegans", "human"]
        for part in path_parts:
            if part.lower() in dataset_names:
                dataset_name = part
                break
        
        # add split method information (if exists)
        if len(path_parts) > 1 and path_parts[-1] in ["random", "cold", "cluster"]:
            dataset_name += f"_{path_parts[-1]}"
    
    # save best validation set model
    if result['val_model']['state_dict'] is not None:
        val_epoch = result['val_model']['epoch']
        val_auc = result['val_model']['auc']
        val_aupr = result['val_model']['aupr']
        val_f1 = result['val_model']['f1']
        
        val_model_filename = f"model_val_{dataset_name}_{esm_info}_{attn_info}_{clip_info}_epoch{val_epoch}_auc{val_auc:.4f}_aupr{val_aupr:.4f}_f1{val_f1:.4f}.pth"
        val_model_save_path = os.path.join(output_dir, val_model_filename)
        
        # save best validation set model
        torch.save({
            'model_state_dict': result['val_model']['state_dict'],
            'dataset': dataset_name,
            'esm_model': esm_model if use_esm else 'None',
            'use_cross_attention': use_cross_attention,
            'use_clip': use_clip,
            'projection_dim': projection_dim if use_clip else None,
            'clip_weight': clip_weight if use_clip else None,
            'best_epoch': val_epoch,
            'hidden_dims': hidden_dims,
            'dropout': dropout,
            'learning_rate': learning_rate,
            'initial_threshold': initial_threshold,
            'min_threshold': min_threshold,
            'contrastive_ratio': contrastive_start_ratio,
            'recall_ratio': target_recall_ratio,
            'metrics': result['val_model']['metrics'],
            'model_type': 'validation_best'
        }, val_model_save_path)
        
        print(f"best validation set model saved to: {val_model_save_path}")
    
    # save best test set model
    if result['test_model'] is not None and result['test_model']['state_dict'] is not None:
        test_epoch = result['test_model']['epoch']
        test_auc = result['test_model']['auc']
        test_aupr = result['test_model']['aupr']
        test_f1 = result['test_model']['f1']
        
        test_model_filename = f"model_test_{dataset_name}_{esm_info}_{attn_info}_{clip_info}_epoch{test_epoch}_auc{test_auc:.4f}_aupr{test_aupr:.4f}_f1{test_f1:.4f}.pth"
        test_model_save_path = os.path.join(output_dir, test_model_filename)
        
        # save best test set model
        torch.save({
            'model_state_dict': result['test_model']['state_dict'],
            'dataset': dataset_name,
            'esm_model': esm_model if use_esm else 'None',
            'use_cross_attention': use_cross_attention,
            'use_clip': use_clip,
            'projection_dim': projection_dim if use_clip else None,
            'clip_weight': clip_weight if use_clip else None,
            'best_epoch': test_epoch,
            'hidden_dims': hidden_dims,
            'dropout': dropout,
            'learning_rate': learning_rate,
            'initial_threshold': initial_threshold,
            'min_threshold': min_threshold,
            'contrastive_ratio': contrastive_start_ratio,
            'recall_ratio': target_recall_ratio,
            'metrics': result['test_model']['metrics'],
            'model_type': 'test_best'
        }, test_model_save_path)
        
        print(f"best test set model saved to: {test_model_save_path}")
    
    # save parameters and results summary to separate text file
    summary_filename = f"summary_{dataset_name}_{esm_info}_{attn_info}_{clip_info}.txt"
    summary_path = os.path.join(output_dir, summary_filename)
    
    with open(summary_path, 'w') as f:
        f.write(f"dataset: {dataset_name}\n")
        f.write(f"ESM model: {esm_model if use_esm else 'None'}\n")
        f.write(f"cross attention: {'enabled' if use_cross_attention else 'disabled'}\n")
        f.write(f"CLIP framework: {'enabled' if use_clip else 'disabled'}\n")
        if use_clip:
            f.write(f"CLIP projection dimension: {projection_dim}\n")
            f.write(f"CLIP loss weight: {clip_weight}\n")
            f.write(f"CLIP temperature parameter: {clip_temperature}\n")
        f.write(f"hidden layer dimensions: {hidden_dims}\n")
        f.write(f"dropout rate: {dropout}\n")
        f.write(f"learning rate: {learning_rate}\n")
        f.write(f"initial threshold: {initial_threshold}\n")
        f.write(f"minimum threshold: {min_threshold}\n")
        f.write(f"contrastive learning start ratio: {contrastive_start_ratio}\n")
        f.write(f"target recall ratio: {target_recall_ratio}\n")
        
        # write best validation set model information
        if result['val_model']['state_dict'] is not None:
            f.write(f"\nbest validation set model (Epoch {result['val_model']['epoch']}):\n")
            if result['val_model']['metrics'] and 'val' in result['val_model']['metrics']:
                val_metrics = result['val_model']['metrics']['val']
                f.write(f"  validation set performance:\n")
                f.write(f"    loss: {val_metrics['loss']:.4f}\n")
                f.write(f"    accuracy: {val_metrics['accuracy']:.4f}\n")
                f.write(f"    AUC: {val_metrics['auc']:.4f}\n")
                f.write(f"    AUPR: {val_metrics['aupr']:.4f}\n")
                f.write(f"    F1: {val_metrics['f1']:.4f}\n")
            
            if result['val_model']['metrics'] and 'test' in result['val_model']['metrics'] and result['val_model']['metrics']['test']:
                test_metrics = result['val_model']['metrics']['test']
                f.write(f"  corresponding test set performance:\n")
                f.write(f"    loss: {test_metrics['loss']:.4f}\n")
                f.write(f"    accuracy: {test_metrics['accuracy']:.4f}\n")
                f.write(f"    AUC: {test_metrics['auc']:.4f}\n")
                f.write(f"    AUPR: {test_metrics['aupr']:.4f}\n")
                f.write(f"    F1: {test_metrics['f1']:.4f}\n")
        
        # write best test set model information
        if result['test_model'] is not None and result['test_model']['state_dict'] is not None:
            f.write(f"\nbest test set model (Epoch {result['test_model']['epoch']}):\n")
            if result['test_model']['metrics'] and 'test' in result['test_model']['metrics']:
                test_metrics = result['test_model']['metrics']['test']
                f.write(f"  test set performance:\n")
                f.write(f"    loss: {test_metrics['loss']:.4f}\n")
                f.write(f"    accuracy: {test_metrics['accuracy']:.4f}\n")
                f.write(f"    AUC: {test_metrics['auc']:.4f}\n")
                f.write(f"    AUPR: {test_metrics['aupr']:.4f}\n")
                f.write(f"    F1: {test_metrics['f1']:.4f}\n")
            
            if result['test_model']['metrics'] and 'val' in result['test_model']['metrics'] and result['test_model']['metrics']['val']:
                val_metrics = result['test_model']['metrics']['val']
                f.write(f"  corresponding validation set performance:\n")
                f.write(f"    loss: {val_metrics['loss']:.4f}\n")
                f.write(f"    accuracy: {val_metrics['accuracy']:.4f}\n")
                f.write(f"    AUC: {val_metrics['auc']:.4f}\n")
                f.write(f"    AUPR: {val_metrics['aupr']:.4f}\n")
                f.write(f"    F1: {val_metrics['f1']:.4f}\n")
    
    print(f"summary of running results saved to: {summary_path}")
    
    # print final performance summary
    print(f"\n=== final performance summary (dataset: {dataset_name}) ===")
    
    # performance of best validation set model
    print(f"\nbest validation set model (Epoch {result['val_model']['epoch']}):")
    if result['val_model']['metrics'] and 'val' in result['val_model']['metrics']:
        val_metrics = result['val_model']['metrics']['val']
        print(f"  validation set: AUC={val_metrics['auc']:.4f}, AUPR={val_metrics['aupr']:.4f}, F1={val_metrics['f1']:.4f}")
    
    if result['val_model']['metrics'] and 'test' in result['val_model']['metrics'] and result['val_model']['metrics']['test']:
        test_metrics = result['val_model']['metrics']['test']
        print(f"  test set: AUC={test_metrics['auc']:.4f}, AUPR={test_metrics['aupr']:.4f}, F1={test_metrics['f1']:.4f}")
    
    # performance of best test set model
    if result['test_model'] is not None:
        print(f"\nbest test set model (Epoch {result['test_model']['epoch']}):")
        if result['test_model']['metrics'] and 'test' in result['test_model']['metrics']:
            test_metrics = result['test_model']['metrics']['test']
            print(f"  test set: AUC={test_metrics['auc']:.4f}, AUPR={test_metrics['aupr']:.4f}, F1={test_metrics['f1']:.4f}")
        
        if result['test_model']['metrics'] and 'val' in result['test_model']['metrics'] and result['test_model']['metrics']['val']:
            val_metrics = result['test_model']['metrics']['val']
            print(f"  validation set: AUC={val_metrics['auc']:.4f}, AUPR={val_metrics['aupr']:.4f}, F1={val_metrics['f1']:.4f}")
    
    # print training parameters
    print(f"\ntraining parameters:")
    print(f"  training epochs: {n_epochs}")
    print(f"  batch size: {batch_size}")
    print(f"  initial threshold: {initial_threshold}")
    print(f"  minimum threshold: {min_threshold}")
    print(f"  contrastive learning start ratio: {contrastive_start_ratio}")
    print(f"  target recall ratio: {target_recall_ratio}")
    print(f"  protein feature extraction: {'ESM2 (' + esm_model + ')' if use_esm else 'traditional amino acid composition'}")
    print(f"  feature fusion method: {'cross attention' if use_cross_attention else 'simple concatenation'}")
    print(f"  CLIP framework: {'enabled' if use_clip else 'disabled'}")
    if use_clip:
        print(f"  CLIP projection dimension: {projection_dim}")
        print(f"  CLIP loss weight: {clip_weight}")
        print(f"  CLIP temperature parameter: {clip_temperature}")
    
    print(f"training finished, results saved to {output_dir} folder.")
    
    return model, history, result

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Enhanced Drug-Target Interaction Prediction with Progressive Sample Selection')
    
    # Dataset parameters
    parser.add_argument('--data_dir', type=str, default='bindingdb/random',
                        # bindingdb
                        # biosnap
                        # celegans
                        # human
                        # biosnap
                        help='Directory containing the drug-target dataset (train/random/test)')
    # python predict1.py --use_cross_attention
    # python predict1.py
    
    # Model parameters
    parser.add_argument('--hidden_dims', type=str, default='512,256,128',
                        help='Hidden dimensions for the neural network, comma-separated')
    parser.add_argument('--dropout', type=float, default=0.3,
                        help='Dropout rate for regularization')
    parser.add_argument('--use_cross_attention', action='store_true',
                        help='Whether to use cross attention mechanism for feature fusion')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=200,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=128,
                        help='Batch size for training')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                        help='Learning rate for optimizer')
    
    # Sample selection parameters
    parser.add_argument('--initial_threshold', type=float, default=0.9,
                        help='Initial confidence threshold for sample selection')
    parser.add_argument('--min_threshold', type=float, default=0.5,
                        help='Minimum confidence threshold for sample selection')
    parser.add_argument('--contrastive_ratio', type=float, default=0.5,
                        help='Remaining sample ratio to start contrastive learning')
    parser.add_argument('--recall_ratio', type=float, default=0.5,
                        help='Target ratio for sample recall')
    
    # Output parameters
    parser.add_argument('--output_dir', type=str, default='drug_target_results',
                        help='Directory to save results and visualizations')
    
    # ESM2 model parameters
    parser.add_argument('--use_esm', action='store_true', default=True,
                        help='Whether to use ESM2 model for protein feature extraction')
    parser.add_argument('--esm_model', type=str, default='esm2_t12_35M_UR50D',
                        choices=['esm2_t6_8M_UR50D', 'esm2_t12_35M_UR50D', 
                                'esm2_t30_150M_UR50D', 'esm2_t33_650M_UR50D', 'esm2_t36_3B_UR50D'],
                        help='ESM2 model version to use for protein feature extraction')
    
    # CLIP parameters
    parser.add_argument('--use_clip', action='store_true', default=True,
                        help='Whether to use CLIP framework for training')
    parser.add_argument('--projection_dim', type=int, default=128,
                        help='Projection dimension for CLIP')
    parser.add_argument('--clip_weight', type=float, default=0.5,
                        help='Weight for CLIP loss')
    parser.add_argument('--clip_temperature', type=float, default=0.07,
                        help='Temperature parameter for CLIP')
    
    parser.add_argument('--use_contrastive', action='store_true', default=False,
                        help='Whether to use contrastive learning')
    
    # python predict1.py
    # python predict1.py --use_cross_attention

    # CLIP model examples
    # python predict1.py --data_dir human/random --use_esm --esm_model esm2_t12_35M_UR50D --use_cross_attention --use_clip
    # python predict1.py --data_dir bindingdb/random --use_esm --esm_model esm2_t12_35M_UR50D --use_clip --projection_dim 256 --clip_weight 0.7
    # python predict1.py --data_dir biosnap/cold --use_esm --esm_model esm2_t33_650M_UR50D --use_cross_attention --use_clip --clip_weight 0.3 --clip_temperature 0.1

    # comparison experiments
    # 1. baseline model (no CLIP)
    # python predict1.py --data_dir human/random --use_esm --esm_model esm2_t12_35M_UR50D --use_cross_attention
    # 2. use CLIP
    # python predict1.py --data_dir human/random --use_esm --esm_model esm2_t12_35M_UR50D --use_cross_attention --use_clip

    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Parse hidden dimensions
    hidden_dims = [int(dim) for dim in args.hidden_dims.split(',')]
    
    print("Running enhanced drug-target interaction prediction with parameters:")
    for arg, value in vars(args).items():
        print(f"  {arg}: {value}")
    
    # Run model with drug-target dataset
    if args.use_clip:
        model, history, best_metrics = enhanced_main_with_clip(
            use_drug_target=True,
            data_dir=args.data_dir,
            n_epochs=args.epochs,
            batch_size=args.batch_size,
            initial_threshold=args.initial_threshold,
            min_threshold=args.min_threshold,
            contrastive_start_ratio=args.contrastive_ratio,
            target_recall_ratio=args.recall_ratio,
            output_dir=args.output_dir,
            learning_rate=args.learning_rate,
            dropout=args.dropout,
            hidden_dims=hidden_dims,
            use_esm=args.use_esm,
            esm_model=args.esm_model,
            use_cross_attention=args.use_cross_attention,
            use_clip=args.use_clip,
            projection_dim=args.projection_dim,
            clip_weight=args.clip_weight,
            clip_temperature=args.clip_temperature
        )
    else:
        model, history, best_metrics = enhanced_main(
            use_drug_target=True,
            data_dir=args.data_dir,
            n_epochs=args.epochs,
            batch_size=args.batch_size,
            initial_threshold=args.initial_threshold,
            min_threshold=args.min_threshold,
            contrastive_start_ratio=args.contrastive_ratio,
            target_recall_ratio=args.recall_ratio,
            output_dir=args.output_dir,
            learning_rate=args.learning_rate,
            dropout=args.dropout,
            hidden_dims=hidden_dims,
            use_esm=args.use_esm,
            esm_model=args.esm_model,
            use_cross_attention=args.use_cross_attention
        )
    
    print(f"Training complete. Results saved to {args.output_dir}") 