import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.datasets import make_moons, make_circles
import random

import esm
from collections import OrderedDict

from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, Lipinski, MACCSkeys
from rdkit import RDLogger
from rdkit import DataStructs

RDLogger.DisableLog('rdApp.*')

# random seed
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed()

# device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ESM2 model layers
ESM_LAYERS = {
    'esm2_t6_8M_UR50D': 6,
    'esm2_t12_35M_UR50D': 12,
    'esm2_t30_150M_UR50D': 30,
    'esm2_t33_650M_UR50D': 33,
    'esm2_t36_3B_UR50D': 36,
}

# ESM2 model dimensions
ESM_DIMS = {
    'esm2_t6_8M_UR50D': 320,
    'esm2_t12_35M_UR50D': 480,
    'esm2_t30_150M_UR50D': 640,
    'esm2_t33_650M_UR50D': 1280,
    'esm2_t36_3B_UR50D': 2560,
}

# get ESM2 model
def get_esm_model(model_name="esm2_t33_650M_UR50D"):
    """
    load specified ESM2 model
    
    parameters:
        model_name: ESM2 model name
    
    returns:
        model: ESM2 model
        batch_converter: batch converter
        device: device
    """
    print(f"loading ESM2 model: {model_name}")
    
    if model_name == "esm2_t33_650M_UR50D":
        model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    elif model_name == "esm2_t36_3B_UR50D":
        model, alphabet = esm.pretrained.esm2_t36_3B_UR50D()
    elif model_name == "esm2_t30_150M_UR50D":
        model, alphabet = esm.pretrained.esm2_t30_150M_UR50D()
    elif model_name == "esm2_t12_35M_UR50D":
        model, alphabet = esm.pretrained.esm2_t12_35M_UR50D()
    elif model_name == "esm2_t6_8M_UR50D":
        model, alphabet = esm.pretrained.esm2_t6_8M_UR50D()
    else:
        raise ValueError(f"不支持的ESM2模型: {model_name}")
    
    batch_converter = alphabet.get_batch_converter()
    model.eval()  # set to evaluation mode

    model_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(model_device)
    
    print(f"ESM2 model {model_name} loaded to {model_device}")
    return model, batch_converter, model_device

# 1. data generation and preparation        
class SyntheticDataset(Dataset):
    def __init__(self, n_samples=1000, noise=0.1, dataset_type="moons"):
        """
        create synthetic binary classification dataset        
        
        parameters:
            n_samples: number of samples
            noise: noise level
            dataset_type: dataset type ("moons" or "circles")
        """
        if dataset_type == "moons":
            X, y = make_moons(n_samples=n_samples, noise=noise, random_state=42)
        elif dataset_type == "circles":
            X, y = make_circles(n_samples=n_samples, noise=noise, factor=0.5, random_state=42)
        else:
            raise ValueError("dataset_type must be 'moons' or 'circles'")
            
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)
        
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class DrugTargetDataset(Dataset):
    """drug-target interaction dataset"""
    
    def __init__(self, data_dir, split='train', feature_dim=1024, esm_model="esm2_t33_650M_UR50D", use_esm=True):
        """
        initialize drug-target dataset
        
        parameters:
            data_dir: data directory, containing train/valid/test subdirectories
            split: dataset split, 'train', 'valid', or 'test'
            feature_dim: feature dimension  512
            esm_model: ESM2 model name
            use_esm: whether to use ESM2 model to extract protein features
        """
        self.data_dir = data_dir
        self.split = split
        self.feature_dim = feature_dim
        self.esm_model = esm_model
        self.use_esm = use_esm
        
        # build file path
        split_dir = os.path.join(data_dir, split).replace('\\', '/')
        self.samples_path = os.path.join(split_dir, 'samples.csv').replace('\\', '/')
        self.smiles_path = os.path.join(split_dir, 'smiles.csv').replace('\\', '/')
        self.sequence_path = os.path.join(split_dir, 'sequence.csv').replace('\\', '/')
        
        print(f"load dataset - directory: {split_dir}")
        print(f"samples file: {self.samples_path}")
        print(f"SMILES file: {self.smiles_path}")
        print(f"sequence file: {self.sequence_path}")
        
        # check if files exist
        for path in [self.samples_path, self.smiles_path, self.sequence_path]:
            if not os.path.exists(path):
                raise FileNotFoundError(f"file not found: {path}")
        
        # load data
        try:
            self.samples_df = pd.read_csv(self.samples_path)
            print(f"samples data shape: {self.samples_df.shape}")
            print(f"samples data columns: {self.samples_df.columns.tolist()}")
            print(f"samples data first 5 rows:\n{self.samples_df.head()}")
        except Exception as e:
            print(f"error loading samples data: {e}")
            raise
        
        try:
            # try different ways to read SMILES file
            try:
                # first try with header
                self.smiles_df = pd.read_csv(self.smiles_path)
                # check if there is only one column and no meaningful column names
                if len(self.smiles_df.columns) == 1 and self.smiles_df.columns[0] in [0, '0', 'Unnamed: 0']:
                    # re-read, without header
                    self.smiles_df = pd.read_csv(self.smiles_path, header=None)
            except:
                # if failed, try without header
                self.smiles_df = pd.read_csv(self.smiles_path, header=None)
            
            print(f"SMILES data shape: {self.smiles_df.shape}")
            print(f"SMILES data columns: {self.smiles_df.columns.tolist()}")
            print(f"SMILES data first 5 rows:\n{self.smiles_df.head()}")
        except Exception as e:
            print(f"error loading SMILES data: {e}")
            raise
        
        try:
            # try different ways to read sequence file
            try:
                # first try with header
                self.sequence_df = pd.read_csv(self.sequence_path)
                # check if there is only one column and no meaningful column names
                if len(self.sequence_df.columns) == 1 and self.sequence_df.columns[0] in [0, '0', 'Unnamed: 0']:
                    # re-read, without header
                    self.sequence_df = pd.read_csv(self.sequence_path, header=None)
            except:
                # if failed, try without header
                self.sequence_df = pd.read_csv(self.sequence_path, header=None)
            
            print(f"sequence data shape: {self.sequence_df.shape}")
            print(f"sequence data columns: {self.sequence_df.columns.tolist()}")
            print(f"sequence data first 5 rows:\n{self.sequence_df.head()}")
        except Exception as e:
            print(f"error loading sequence data: {e}")
            raise
        
        # extract labels
        try:
            self.interactions = self.samples_df['interactions'].values.astype(np.int64)
            print(f"interaction label statistics: positive samples={np.sum(self.interactions)}, negative samples={len(self.interactions) - np.sum(self.interactions)}")
        except Exception as e:
            print(f"error extracting interaction labels: {e}")
            raise
        
        # create features
        self._create_features()
        
        print(f"loaded {split} dataset: {len(self.interactions)} samples, feature dimension: {self.features.shape[1]}")
        print(f"feature statistics: mean={torch.mean(self.features).item():.4f}, std={torch.std(self.features).item():.4f}")
        print(f"label distribution: {torch.bincount(self.labels).tolist()}")
    
    def _create_features(self):
        """create drug and target features"""
        # get SMILES and sequence indices from samples
        smiles_indices = self.samples_df['smiles'].values
        sequence_indices = self.samples_df['sequence'].values
        
        # ensure indices are integers
        try:
            smiles_indices = [int(idx) for idx in smiles_indices]
            sequence_indices = [int(idx) for idx in sequence_indices]
        except Exception as e:
            print(f"error converting indices: {e}")
            print(f"smiles_indices type: {type(smiles_indices)}, example: {smiles_indices[:5] if len(smiles_indices) > 5 else smiles_indices}")
            print(f"sequence_indices type: {type(sequence_indices)}, example: {sequence_indices[:5] if len(sequence_indices) > 5 else sequence_indices}")
        
        # get corresponding SMILES and sequence strings
        self.smiles_strings = []
        for idx in smiles_indices:
            try:
                # according to the log output, SMILES data has two columns, the second column is the actual SMILES string
                if len(self.smiles_df.columns) > 1 and 'smiles' in self.smiles_df.columns:
                    self.smiles_strings.append(self.smiles_df.iloc[idx, self.smiles_df.columns.get_loc('smiles')])
                else:
                    # use the second column (index 1) as the SMILES string by default
                    self.smiles_strings.append(self.smiles_df.iloc[idx, 1])
            except Exception as e:
                print(f"error getting SMILES, index: {idx}, error: {e}")
                self.smiles_strings.append("")  # use empty string as default value
        
        self.sequence_strings = []
        for idx in sequence_indices:
            try:
                # same as SMILES, sequence data also has two columns, the second column is the actual sequence string
                if len(self.sequence_df.columns) > 1 and 'sequence' in self.sequence_df.columns:
                    self.sequence_strings.append(self.sequence_df.iloc[idx, self.sequence_df.columns.get_loc('sequence')])
                else:
                    # use the second column (index 1) as the sequence string by default
                    self.sequence_strings.append(self.sequence_df.iloc[idx, 1])
            except Exception as e:
                print(f"error getting sequence, index: {idx}, error: {e}")
                self.sequence_strings.append("")  # use empty string as default value
        
        # print the first few SMILES and sequence strings for debugging
        print(f"first 5 SMILES strings: {self.smiles_strings[:5]}")
        print(f"first 5 sequence strings: {self.sequence_strings[:5]}")
        
        # generate features
        self.drug_features = self._generate_drug_features(self.smiles_strings)
        self.target_features = self._generate_target_features(self.sequence_strings)
        
        # concatenate features
        self.features = np.concatenate([self.drug_features, self.target_features], axis=1)
        self.features = torch.FloatTensor(self.features)
        self.labels = torch.LongTensor(self.interactions)
    
    def _generate_drug_features(self, smiles_list):
        """
        generate drug features from SMILES strings
        use RDKit to generate molecular graph and extract Morgan fingerprint and other molecular descriptors
        """
        print("using RDKit to generate drug features...")
        drug_dim = self.feature_dim // 2
        features = np.zeros((len(smiles_list), drug_dim))
        
        # set Morgan fingerprint parameters
        morgan_radius = 2  # radius
        morgan_nBits = min(1024, drug_dim // 2)  # fingerprint length
        
        # record the number of valid molecules
        valid_mol_count = 0
        invalid_mol_count = 0
        
        for i, smiles in enumerate(tqdm(smiles_list, desc="processing molecules")):
            # type check, ensure smiles is a string
            if not isinstance(smiles, str):
                try:
                    smiles = str(smiles)
                except:
                    print(f"warning: SMILES at index {i} cannot be converted to string: {smiles}, type: {type(smiles)}")
                    smiles = ""  # use empty string as default value
            
            # try to convert SMILES to RDKit molecule object
            try:
                mol = Chem.MolFromSmiles(smiles)
                if mol is None:
                    invalid_mol_count += 1
                    # if conversion fails, use zero vector
                    features[i] = np.zeros(drug_dim)
                    continue
                
                valid_mol_count += 1
                
                # 1. calculate Morgan fingerprint (ECFP)
                morgan_fp = AllChem.GetMorganFingerprintAsBitVect(mol, morgan_radius, nBits=morgan_nBits)
                morgan_features = np.zeros((1,))
                DataStructs.ConvertToNumpyArray(morgan_fp, morgan_features)
                
                # 2. calculate MACCS key fingerprint (166 bits)
                maccs_fp = MACCSkeys.GenMACCSKeys(mol)
                maccs_features = np.zeros((1,))
                DataStructs.ConvertToNumpyArray(maccs_fp, maccs_features)
                
                # 3. calculate molecular descriptors
                descriptors = []
                # molecular weight
                descriptors.append(Descriptors.MolWt(mol))
                # LogP (octanol-water partition coefficient)
                descriptors.append(Descriptors.MolLogP(mol))
                # topological polar surface area
                descriptors.append(Descriptors.TPSA(mol))
                # number of hydrogen bond donors
                descriptors.append(Lipinski.NumHDonors(mol))
                # number of hydrogen bond acceptors
                descriptors.append(Lipinski.NumHAcceptors(mol))
                # number of rotatable bonds
                descriptors.append(Descriptors.NumRotatableBonds(mol))
                # number of aromatic rings
                descriptors.append(Descriptors.NumAromaticRings(mol))
                # number of heterocyclic rings
                descriptors.append(Descriptors.NumAliphaticHeterocycles(mol))
                # number of saturated rings
                descriptors.append(Descriptors.NumSaturatedRings(mol))
                # number of heteroatoms
                descriptors.append(Descriptors.NumHeteroatoms(mol))
                # number of heavy atoms
                descriptors.append(mol.GetNumHeavyAtoms())
                # total number of atoms
                descriptors.append(mol.GetNumAtoms())
                
                # normalize descriptors
                descriptors = np.array(descriptors)
                descriptors = (descriptors - np.mean(descriptors)) / (np.std(descriptors) + 1e-8)
                
                # concatenate all features
                all_features = np.concatenate([
                    morgan_features, 
                    maccs_features, 
                    descriptors
                ])
                
                # if feature dimension exceeds target dimension, truncate
                if len(all_features) > drug_dim:
                    all_features = all_features[:drug_dim]
                # if feature dimension is less than target dimension, pad
                elif len(all_features) < drug_dim:
                    padding = np.zeros(drug_dim - len(all_features))
                    all_features = np.concatenate([all_features, padding])
                
                features[i] = all_features
                
            except Exception as e:
                print(f"error processing SMILES: {smiles}, error: {str(e)}")
                features[i] = np.zeros(drug_dim)
        
        print(f"molecules processed: {valid_mol_count} valid molecules, {invalid_mol_count} invalid molecules")
        
        # normalize features (column-wise)
        features_mean = np.mean(features, axis=0)
        features_std = np.std(features, axis=0)
        # avoid division by zero
        features_std = np.where(features_std == 0, 1e-8, features_std)
        features = (features - features_mean) / features_std
        
        # handle infinity and NaN values
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

        return features
    
    def _generate_target_features(self, sequence_list):
        """
        generate target features from protein sequences
        use ESM2 model to extract protein sequence features
        if ESM2 is not used, use amino acid composition and some simple sequence features
        """
        target_dim = self.feature_dim // 2
        
        if self.use_esm:
            print(f"using ESM2 model {self.esm_model} to extract protein features...")
            
            # check cache directory
            cache_dir = os.path.join(self.data_dir, f"esm_cache_{self.esm_model}")
            os.makedirs(cache_dir, exist_ok=True)
            
            # create mapping from sequence to index, for caching
            unique_sequences = {}
            for i, seq in enumerate(sequence_list):
                if seq not in unique_sequences:
                    unique_sequences[seq] = []
                unique_sequences[seq].append(i)
            
            print(f"there are {len(sequence_list)} sequences in the dataset, with {len(unique_sequences)} unique sequences")
            
            # initialize feature array
            features = np.zeros((len(sequence_list), target_dim))
            
            # load ESM2 model
            model, batch_converter, model_device = get_esm_model(self.esm_model)
            
            # get ESM2 model output layer
            last_layer = ESM_LAYERS.get(self.esm_model, 33)
            
            # set feature dimension
            esm_dim = ESM_DIMS.get(self.esm_model, 1280)
            
            # batch size - increase batch size to improve efficiency
            batch_size = 1  # can be adjusted according to GPU memory
            
            # process unique sequences
            sequences_to_process = []
            indices_to_process = []
            
            for seq, indices in unique_sequences.items():
                # generate cache file name
                seq_hash = str(hash(seq) % 10000000)
                cache_file = os.path.join(cache_dir, f"seq_{seq_hash}.npy")
                
                if os.path.exists(cache_file):
                    # if cache exists, load directly
                    try:
                        cached_features = np.load(cache_file)
                        for idx in indices:
                            features[idx] = cached_features
                    except Exception as e:
                        print(f"error loading cache file {cache_file}: {e}")
                        sequences_to_process.append(seq)
                        indices_to_process.append(indices)
                else:
                    # if cache does not exist, add to processing list
                    sequences_to_process.append(seq)
                    indices_to_process.append(indices)
            
            print(f"number of unique sequences to process: {len(sequences_to_process)}")
            
            # batch process sequences
            for i in tqdm(range(0, len(sequences_to_process), batch_size), desc="extracting protein features"):
                batch_end = min(i + batch_size, len(sequences_to_process))
                batch_sequences = sequences_to_process[i:batch_end]
                batch_indices = indices_to_process[i:batch_end]
                
                # prepare batch data
                batch_data = [(f"protein_{j}", seq) for j, seq in enumerate(batch_sequences)]
                
                try:
                    # convert sequences to model input
                    batch_labels, batch_strs, batch_tokens = batch_converter(batch_data)
                    
                    # check sequence length, if too long may cause memory issues
                    max_length = batch_tokens.size(1)
                    if max_length > 8196:
                        print(f"warning: batch contains sequence of length {max_length}, may cause memory issues")
                    
                    # move data to device
                    batch_tokens = batch_tokens.to(model_device)
                    
                    # use ESM2 model to extract features
                    with torch.no_grad():
                        results = model(batch_tokens, repr_layers=[last_layer], return_contacts=False)
                    
                    # get embedding for each sequence
                    token_embeddings = results["representations"][last_layer]
                    
                    # process each sequence
                    for j, (seq_embedding, seq, indices) in enumerate(zip(token_embeddings, batch_sequences, batch_indices)):
                        # use average pooling to get sequence representation (remove special tokens)
                        seq_embedding = seq_embedding[1:len(batch_strs[j])+1].mean(dim=0)
                        
                        # map ESM2 features to target dimension
                        if esm_dim > target_dim:
                            # if ESM2 dimension is greater than target dimension, use linear projection
                            seq_features = seq_embedding[:target_dim].cpu().numpy()
                        else:
                            # if ESM2 dimension is less than target dimension, use padding
                            seq_features = np.zeros(target_dim)
                            seq_features[:esm_dim] = seq_embedding.cpu().numpy()
                        
                        # save to cache
                        seq_hash = str(hash(seq) % 10000000)
                        cache_file = os.path.join(cache_dir, f"seq_{seq_hash}.npy")
                        try:
                            np.save(cache_file, seq_features)
                        except Exception as e:
                            print(f"error saving cache file {cache_file}: {e}")
                        
                        # fill into feature array
                        for idx in indices:
                            features[idx] = seq_features
                
                except Exception as e:
                    print(f"error processing batch {i}: {str(e)}")
                    # for incorrect batches, use simple feature extraction method
                    for j, (seq, indices) in enumerate(zip(batch_sequences, batch_indices)):
                        simple_features = self._extract_simple_protein_features(seq, target_dim)
                        for idx in indices:
                            features[idx] = simple_features
            
            # clean up GPU memory
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                
        else:
            print("using simple amino acid composition features to extract protein features...")
            features = np.zeros((len(sequence_list), target_dim))
            
            for i, seq in enumerate(sequence_list):
                features[i] = self._extract_simple_protein_features(seq, target_dim)
        
        # normalize features
        features = (features - np.mean(features, axis=0)) / (np.std(features, axis=0) + 1e-8)
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
        
        return features
    
    def _extract_simple_protein_features(self, seq, target_dim):
        """extract simple protein features, as a backup method for ESM2"""
        # type check, ensure seq is a string
        if not isinstance(seq, str):
            # if not a string, try to convert
            try:
                seq = str(seq)
            except:
                print(f"warning: sequence cannot be converted to string: {seq}, type: {type(seq)}")
                seq = ""  # use empty string as default value
        
        # amino acid alphabet
        amino_acids = "ACDEFGHIKLMNPQRSTVWY"
        
        # 1. calculate amino acid composition
        aa_comp = np.zeros(20)
        for j, aa in enumerate(amino_acids):
            aa_comp[j] = seq.count(aa) / (len(seq) + 1e-8)
        
        # 2. calculate some basic sequence features
        length = len(seq)
        hydrophobic = seq.count('A') + seq.count('I') + seq.count('L') + seq.count('M') + seq.count('F') + seq.count('W') + seq.count('V')
        polar = seq.count('N') + seq.count('Q') + seq.count('S') + seq.count('T') + seq.count('Y')
        positive = seq.count('R') + seq.count('K') + seq.count('H')
        negative = seq.count('D') + seq.count('E')
        
        # normalize
        hydrophobic /= length if length > 0 else 1
        polar /= length if length > 0 else 1
        positive /= length if length > 0 else 1
        negative /= length if length > 0 else 1
        
        # 3. generate vector based on these features
        seed = hash(seq) % 10000
        np.random.seed(seed)
        
        # basic features
        base_features = np.concatenate([
            aa_comp, 
            [hydrophobic, polar, positive, negative]
        ])
        
        # expand to full dimension
        expanded = np.random.normal(0, 0.1, target_dim)
        for j, val in enumerate(base_features):
            if j < len(expanded):
                expanded[j] = val
        
        return expanded
    
    def __len__(self):
        return len(self.interactions)
    
    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

# 2. simple neural network model
class SimpleNN(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=32):
        super(SimpleNN, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2)
        )
        
    def forward(self, x):
        return self.model(x)


# modified drug-target interaction prediction model
class DrugTargetNN(nn.Module):
    def __init__(self, input_dim=1024, hidden_dims=[512, 256, 128], dropout_rate=0.2, use_cross_attention=False):
        """
        drug-target interaction prediction model
        
        parameters:
            input_dim: input feature dimension
            hidden_dims: hidden layer dimension list
            dropout_rate: dropout rate, for regularization
            use_cross_attention: whether to use cross-attention mechanism
        """
        super(DrugTargetNN, self).__init__()
        
        self.use_cross_attention = use_cross_attention
        self.input_dim = input_dim
        
        # assume drug and target feature dimension are equal
        feature_dim = input_dim // 2
        
        # if use_cross_attention:
        #     # cross-attention module
        #     self.cross_attention = CrossAttention(
        #         drug_dim=feature_dim, 
        #         target_dim=feature_dim, 
        #         hidden_dim=min(128, feature_dim),
        #         num_heads=min(8, feature_dim // 16)  # ensure number of heads is not too large
        #     )
        
        # build multi-layer network
        layers = []
        
        # input layer -> first hidden layer
        layers.append(nn.Linear(input_dim, hidden_dims[0]))
        layers.append(nn.BatchNorm1d(hidden_dims[0]))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(dropout_rate))
        
        # intermediate hidden layers
        for i in range(len(hidden_dims) - 1):
            layers.append(nn.Linear(hidden_dims[i], hidden_dims[i + 1]))
            layers.append(nn.BatchNorm1d(hidden_dims[i + 1]))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
        
        # output layer
        layers.append(nn.Linear(hidden_dims[-1], 2))
        
        self.model = nn.Sequential(*layers)
        
        # attention weights, for visualization and interpretation
        self.attention_weights = None
    
    def forward(self, x):
        batch_size = x.size(0)
        feature_dim = self.input_dim // 2
        
        if self.use_cross_attention:
            # separate drug and target features
            drug_features = x[:, :feature_dim]
            target_features = x[:, feature_dim:]
            
            # apply cross-attention
            enhanced_drug, enhanced_target, drug_attn, target_attn = self.cross_attention(
                drug_features, target_features
            )
            
            # save attention weights for visualization
            self.attention_weights = {
                'drug_to_target': drug_attn,
                'target_to_drug': target_attn
            }
            
            # recombine features
            x = torch.cat([enhanced_drug, enhanced_target], dim=1)
        
        # predict through model
        return self.model(x)

# 3. progressive sample selection manager
class ProgressiveSampleManager:
    def __init__(self, dataset, initial_threshold=0.9, threshold_decay=0.1, min_threshold=0.6, 
                 min_remaining_ratio=0.5, target_recall_ratio=0.7):
        """
        progressive sample selection manager
        
        parameters:
            dataset: original dataset
            initial_threshold: initial confidence threshold
            threshold_decay: threshold decay step
            min_threshold: minimum threshold
            min_remaining_ratio: minimum remaining sample ratio
            target_recall_ratio: target ratio after sample recall
        """
        self.dataset = dataset
        self.initial_threshold = initial_threshold
        self.current_threshold = initial_threshold
        self.threshold_decay = threshold_decay
        self.min_threshold = min_threshold
        self.min_remaining_ratio = min_remaining_ratio
        self.target_recall_ratio = target_recall_ratio
        
        self.n_total = len(dataset)
        self.remaining_indices = list(range(self.n_total))
        self.easy_positive_indices = []
        self.easy_negative_indices = []
        self.recalled_indices = []  # new: record recalled sample indices
        
    def update_samples(self, model, device):
        """update sample set based on model prediction"""
        # calculate current remaining sample ratio
        current_ratio = len(self.remaining_indices) / self.n_total
        
        # if remaining sample ratio is less than minimum threshold, execute sample recall
        if current_ratio < self.min_remaining_ratio:
            self._recall_samples()
            return False
        
        # create current remaining sample data loader
        subset = Subset(self.dataset, self.remaining_indices)
        loader = DataLoader(subset, batch_size=64, shuffle=False)
        
        model.eval()
        all_probs = []
        all_labels = []
        
        with torch.no_grad():
            for X, y in loader:
                X, y = X.to(device), y.to(device)
                outputs = model(X)
                
                # handle different model output formats
                if isinstance(outputs, dict):
                    logits = outputs['logits']
                else:
                    logits = outputs
                
                probs = torch.softmax(logits, dim=1)
                all_probs.append(probs.cpu())
                all_labels.append(y.cpu())
        
        all_probs = torch.cat(all_probs, dim=0)
        all_labels = torch.cat(all_labels, dim=0)
        
        # find high confidence samples
        new_remaining = []
        new_easy_pos = []
        new_easy_neg = []
        
        for i, idx in enumerate(self.remaining_indices):
            label = all_labels[i].item()
            prob = all_probs[i, label].item()  # confidence for corresponding class
            
            if prob >= self.current_threshold:
                # high confidence samples removed from training set
                if label == 1:
                    new_easy_pos.append(idx)
                else:
                    new_easy_neg.append(idx)
            else:
                # keep low confidence samples
                new_remaining.append(idx)
        
        # update index lists
        self.easy_positive_indices.extend(new_easy_pos)
        self.easy_negative_indices.extend(new_easy_neg)
        self.remaining_indices = new_remaining
        
        print(f"current threshold: {self.current_threshold:.2f}, "
              f"removed {len(new_easy_pos)} easy positive samples, {len(new_easy_neg)} easy negative samples, "
              f"remaining samples: {len(self.remaining_indices)}/{self.n_total} "
              f"({len(self.remaining_indices)/self.n_total*100:.1f}%)")
        
        # if too few samples are filtered out, decrease threshold
        if len(new_easy_pos) + len(new_easy_neg) < 0.05 * self.n_total:
            self.current_threshold = max(self.current_threshold - self.threshold_decay, self.min_threshold)
            print(f"sample selection efficiency low, decrease threshold to {self.current_threshold:.2f}")
        
        # check if remaining sample ratio is less than threshold, if so execute sample recall
        if len(self.remaining_indices) / self.n_total < self.min_remaining_ratio:
            self._recall_samples()
        
        return True
    
    def _recall_samples(self):
        """recall samples from easy samples, to reach target ratio"""
        current_ratio = len(self.remaining_indices) / self.n_total
        if current_ratio >= self.target_recall_ratio:
            return  # if current ratio is already at target, no need to recall
        
        # calculate number of samples to recall
        recall_needed = int(self.n_total * self.target_recall_ratio) - len(self.remaining_indices)
        
        # ensure not exceeding available easy samples
        available_samples = len(self.easy_positive_indices) + len(self.easy_negative_indices)
        recall_count = min(recall_needed, available_samples)
        
        if recall_count <= 0:
            return  # no samples to recall
        
        # calculate number of positive and negative samples to recall, try to keep balance
        pos_ratio = len(self.easy_positive_indices) / (len(self.easy_positive_indices) + len(self.easy_negative_indices))
        recall_pos_count = int(recall_count * pos_ratio)
        recall_neg_count = recall_count - recall_pos_count
        
        # adjust count, ensure not exceeding available samples
        recall_pos_count = min(recall_pos_count, len(self.easy_positive_indices))
        recall_neg_count = min(recall_neg_count, len(self.easy_negative_indices))
        
        # randomly select samples to recall
        recall_pos_indices = []
        if recall_pos_count > 0:
            recall_pos_indices = random.sample(self.easy_positive_indices, recall_pos_count)
            # remove recalled samples from easy positive indices
            self.easy_positive_indices = [idx for idx in self.easy_positive_indices if idx not in recall_pos_indices]
        
        recall_neg_indices = []
        if recall_neg_count > 0:
            recall_neg_indices = random.sample(self.easy_negative_indices, recall_neg_count)
            # remove recalled samples from easy negative indices
            self.easy_negative_indices = [idx for idx in self.easy_negative_indices if idx not in recall_neg_indices]
        
        # add recalled samples to training set
        recalled_indices = recall_pos_indices + recall_neg_indices
        self.remaining_indices.extend(recalled_indices)
        self.recalled_indices.extend(recalled_indices)  # record recalled samples
        
        print(f"sample recall: recall {len(recalled_indices)} samples "
              f"({len(recall_pos_indices)} positive samples, {len(recall_neg_indices)} negative samples), "
              f"current training set size: {len(self.remaining_indices)}/{self.n_total} "
              f"({len(self.remaining_indices)/self.n_total*100:.1f}%)")
    
    def get_training_indices(self):
        """get current training set indices"""
        return self.remaining_indices
    
    def get_contrastive_batch(self, batch_size=32):
        """get contrastive learning batch"""
        # get positive samples from easy samples
        pos_samples = min(batch_size // 2, len(self.easy_positive_indices))
        neg_samples = min(batch_size // 2, len(self.easy_negative_indices))
        
        if pos_samples == 0 or neg_samples == 0:
            return None, None, None, None
        
        pos_indices = random.sample(self.easy_positive_indices, pos_samples)
        neg_indices = random.sample(self.easy_negative_indices, neg_samples)
        
        # get negative samples from remaining samples
        if len(self.remaining_indices) > batch_size:
            contrast_indices = random.sample(self.remaining_indices, batch_size)
        else:
            contrast_indices = self.remaining_indices
            
        # get data
        X_easy = torch.stack([self.dataset[i][0] for i in pos_indices + neg_indices])
        y_easy = torch.stack([self.dataset[i][1] for i in pos_indices + neg_indices])
        X_contrast = torch.stack([self.dataset[i][0] for i in contrast_indices])
        y_contrast = torch.stack([self.dataset[i][1] for i in contrast_indices])
        
        return X_easy, y_easy, X_contrast, y_contrast

# 4. training function
def train_model(model, dataset, sample_manager, n_epochs=50, batch_size=64, 
                learning_rate=0.001, contrastive_start_ratio=0.5, device=device,
                val_dataset=None):
    """
    train model, implement progressive sample selection strategy
    
    parameters:
        model: neural network model
        dataset: dataset
        sample_manager: sample manager
        n_epochs: training epochs
        batch_size: batch size
        learning_rate: learning rate
        contrastive_start_ratio: start contrastive learning remaining sample ratio
        device: training device
        val_dataset: validation dataset, if provided, model will be evaluated during training
    """
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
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
    
    # initialize counter
    sample_update_epochs = 5  # update sample set every 5 epochs
    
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
            loss = criterion(outputs, y)
            
            # if contrastive learning is enabled, add contrastive loss
            if use_contrastive:
                X_easy, y_easy, X_contrast, y_contrast = sample_manager.get_contrastive_batch()
                if X_easy is not None:
                    X_easy, y_easy = X_easy.to(device), y_easy.to(device)
                    X_contrast, y_contrast = X_contrast.to(device), y_contrast.to(device)
                    
                    # easy sample output
                    easy_outputs = model(X_easy)
                    # contrast sample output
                    contrast_outputs = model(X_contrast)
                    
                    # calculate contrastive loss (here we use simple cross-entropy as an example)
                    contrastive_loss = criterion(easy_outputs, y_easy)
                    loss = loss + 0.5 * contrastive_loss
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
            # calculate accuracy
            _, predicted = torch.max(outputs.data, 1)
            total += y.size(0)
            correct += (predicted == y).sum().item()
        
        # calculate epoch average loss and accuracy
        epoch_loss = running_loss / len(train_loader)
        epoch_accuracy = correct / total
        
        history['loss'].append(epoch_loss)
        history['accuracy'].append(epoch_accuracy)
        
        # if validation set is provided, evaluate model
        if val_dataset is not None and (epoch + 1) % 5 == 0:
            val_loss, val_accuracy, val_auc, fpr, tpr, val_aupr, precision, recall, val_f1 = evaluate_model(model, val_dataset, criterion, device, batch_size)
            history['val_loss'].append(val_loss)
            history['val_accuracy'].append(val_accuracy)
            history['val_auc'].append(val_auc)
            history['val_aupr'].append(val_aupr)  # save AUPR
            history['val_f1'].append(val_f1)      # save F1
            history['val_fpr'].append(fpr)
            history['val_tpr'].append(tpr)
            history['val_precision'].append(precision)  # save Precision
            history['val_recall'].append(recall)        # save Recall
            
            print(f"Epoch {epoch+1}/{n_epochs}, Loss: {epoch_loss:.4f}, Accuracy: {epoch_accuracy:.4f}, "
                  f"Val Loss: {val_loss:.4f}, Val Accuracy: {val_accuracy:.4f}, Val AUC: {val_auc:.4f}, "
                  f"Val AUPR: {val_aupr:.4f}, Val F1: {val_f1:.4f}, Remaining: {remaining_ratio:.2%}")
        else:
            print(f"Epoch {epoch+1}/{n_epochs}, Loss: {epoch_loss:.4f}, Accuracy: {epoch_accuracy:.4f}, "
                  f"Remaining: {remaining_ratio:.2%}")
        
        # update sample set every certain number of epochs
        if (epoch + 1) % sample_update_epochs == 0:
            sample_manager.update_samples(model, device)
            # record current threshold
            history['threshold'].append(sample_manager.current_threshold)
    
    return history

def evaluate_model(model, dataset, criterion, device, batch_size=64):
    """evaluate model performance on validation set or test set"""
    from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score, f1_score
    
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    running_loss = 0.0
    correct = 0
    total = 0
    
    all_probs = []
    all_labels = []
    all_preds = []
    
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            outputs = model(X)
            
            # handle different model output formats
            if isinstance(outputs, dict):
                logits = outputs['logits']
            else:
                logits = outputs
                
            loss = criterion(logits, y)
            
            running_loss += loss.item()
            
            probs = torch.softmax(logits, dim=1)
            all_probs.append(probs[:, 1].cpu().numpy())  # get probability of positive class
            all_labels.append(y.cpu().numpy())
            
            _, predicted = torch.max(logits.data, 1)
            all_preds.append(predicted.cpu().numpy())
            total += y.size(0)
            correct += (predicted == y).sum().item()
    
    # calculate average loss and accuracy
    avg_loss = running_loss / len(loader)
    accuracy = correct / total
    
    # merge all batch results
    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)
    all_preds = np.concatenate(all_preds)
    
    # calculate ROC curve and AUC
    fpr, tpr, _ = roc_curve(all_labels, all_probs)
    roc_auc = auc(fpr, tpr)
    
    # calculate PR curve and AUPR
    precision, recall, _ = precision_recall_curve(all_labels, all_probs)
    aupr = average_precision_score(all_labels, all_probs)
    
    # calculate F1 score
    f1 = f1_score(all_labels, all_preds)
    
    return avg_loss, accuracy, roc_auc, fpr, tpr, aupr, precision, recall, f1

# 5. visualization function
def plot_decision_boundary(model, X, y, title=None):
    """plot decision boundary"""
    model.eval()
    
    # set grid range
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    h = 0.01  # grid step
    
    # generate grid point coordinates
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    
    # predict grid point class
    with torch.no_grad():
        grid_points = torch.FloatTensor(np.c_[xx.ravel(), yy.ravel()]).to(device)
        outputs = model(grid_points)
        _, predicted = torch.max(outputs, 1)
        Z = predicted.cpu().numpy().reshape(xx.shape)
    
    # plot decision boundary and sample points
    plt.figure(figsize=(10, 8))
    plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.coolwarm)
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.coolwarm, edgecolors='k')
    
    if title:
        plt.title(title)
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    
    return plt

def visualize_training_process(model, dataset, sample_manager, history, output_dir='picture'):
    """visualize training process"""
    # ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. plot loss and accuracy curve
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.plot(history['loss'])
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    
    plt.subplot(1, 3, 2)
    plt.plot(history['accuracy'])
    plt.title('Training Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    
    plt.subplot(1, 3, 3)
    plt.plot(history['remaining_ratio'])
    plt.title('Remaining Samples Ratio')
    plt.xlabel('Epoch')
    plt.ylabel('Ratio')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_metrics.png'))
    plt.close()
    
    # check if it is a synthetic dataset, only synthetic dataset can plot decision boundary and sample distribution
    if hasattr(dataset, 'X') and dataset.X.shape[1] == 2:
        # 2. visualize sample distribution and decision boundary
        X_all = dataset.X.numpy()
        y_all = dataset.y.numpy()
        
        # get different types of sample indices
        remaining_indices = np.array(sample_manager.remaining_indices)
        easy_pos_indices = np.array(sample_manager.easy_positive_indices)
        easy_neg_indices = np.array(sample_manager.easy_negative_indices)
        recalled_indices = np.array(sample_manager.recalled_indices)
        
        plt.figure(figsize=(15, 5))
        
        # original data distribution
        plt.subplot(1, 3, 1)
        plt.scatter(X_all[:, 0], X_all[:, 1], c=y_all, cmap=plt.cm.coolwarm, edgecolors='k')
        plt.title('Original Data Distribution')
        
        # remaining sample distribution
        plt.subplot(1, 3, 2)
        if len(remaining_indices) > 0:
            plt.scatter(X_all[remaining_indices, 0], X_all[remaining_indices, 1], 
                       c=y_all[remaining_indices], cmap=plt.cm.coolwarm, edgecolors='k')
        plt.title('Remaining Samples')
        
        # easy sample distribution
        plt.subplot(1, 3, 3)
        if len(easy_pos_indices) > 0:
            plt.scatter(X_all[easy_pos_indices, 0], X_all[easy_pos_indices, 1], 
                       c='green', marker='^', label='Easy Positive')
        if len(easy_neg_indices) > 0:
            plt.scatter(X_all[easy_neg_indices, 0], X_all[easy_neg_indices, 1], 
                       c='red', marker='x', label='Easy Negative')
        if len(recalled_indices) > 0:
            plt.scatter(X_all[recalled_indices, 0], X_all[recalled_indices, 1], 
                       c='blue', marker='o', label='Recalled')
        plt.title('Sample Distribution')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'sample_distribution.png'))
        plt.close()
        
        # 3. plot decision boundary
        plot = plot_decision_boundary(model, X_all, y_all, title='Final Decision Boundary')
        plot.savefig(os.path.join(output_dir, 'decision_boundary.png'))
        plt.close()
    else:
        # for high-dimensional data, plot sample management statistics
        plt.figure(figsize=(15, 5))
        
        # sample distribution pie chart
        plt.subplot(1, 3, 1)
        remaining = len(sample_manager.remaining_indices)
        easy_pos = len(sample_manager.easy_positive_indices)
        easy_neg = len(sample_manager.easy_negative_indices)
        recalled = len(sample_manager.recalled_indices)
        
        labels = ['Remaining', 'Easy Positive', 'Easy Negative', 'Recalled']
        sizes = [remaining, easy_pos, easy_neg, recalled]
        colors = ['blue', 'green', 'red', 'orange']
        
        plt.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%')
        plt.title('Sample Distribution')
        
        # positive and negative sample ratio
        plt.subplot(1, 3, 2)
        # get labels in current training set
        train_indices = sample_manager.get_training_indices()
        if len(train_indices) > 0:
            y_train = np.array([dataset[i][1].item() for i in train_indices])
            pos_count = np.sum(y_train == 1)
            neg_count = np.sum(y_train == 0)
            
            plt.bar(['Negative', 'Positive'], [neg_count, pos_count])
            plt.title('Class Distribution in Training Set')
            plt.ylabel('Count')
        
        # threshold change
        plt.subplot(1, 3, 3)
        plt.plot(range(len(history['threshold'])), history['threshold'])
        plt.title('Confidence Threshold')
        plt.xlabel('Update Step')
        plt.ylabel('Threshold')
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'sample_statistics.png'))
        plt.close()
        
        # if validation set evaluation results, plot ROC curve and PR curve
        if 'val_auc' in history:
            plt.figure(figsize=(15, 6))
            
            # plot ROC curve
            plt.subplot(1, 2, 1)
            if 'val_fpr' in history and 'val_tpr' in history:
                for i, (fpr, tpr, auc_score) in enumerate(zip(history['val_fpr'], history['val_tpr'], history['val_auc'])):
                    plt.plot(fpr, tpr, lw=2, label=f'Epoch {i*5}: AUC = {auc_score:.3f}')
                
                plt.plot([0, 1], [0, 1], 'k--', lw=2)
                plt.xlim([0.0, 1.0])
                plt.ylim([0.0, 1.05])
                plt.xlabel('False Positive Rate')
                plt.ylabel('True Positive Rate')
                plt.title('ROC Curves')
                plt.legend(loc="lower right")
            
            # plot PR curve
            plt.subplot(1, 2, 2)
            if 'val_precision' in history and 'val_recall' in history and 'val_aupr' in history:
                for i, (precision, recall, aupr_score) in enumerate(zip(history['val_precision'], history['val_recall'], history['val_aupr'])):
                    plt.plot(recall, precision, lw=2, label=f'Epoch {i*5}: AUPR = {aupr_score:.3f}')
                
                plt.xlim([0.0, 1.0])
                plt.ylim([0.0, 1.05])
                plt.xlabel('Recall')
                plt.ylabel('Precision')
                plt.title('Precision-Recall Curves')
                plt.legend(loc="lower left")
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'performance_curves.png'))
            plt.close()
            
            # plot F1 score change
            if 'val_f1' in history:
                plt.figure(figsize=(8, 6))
                plt.plot(range(0, len(history['val_f1'])*5, 5), history['val_f1'], marker='o')
                plt.title('F1 Score')
                plt.xlabel('Epoch')
                plt.ylabel('F1 Score')
                plt.grid(True)
                plt.savefig(os.path.join(output_dir, 'f1_score.png'))
                plt.close()

# 6. main function
def main(dataset_type='moons', n_samples=1000, noise=0.1, n_epochs=50, 
         batch_size=64, initial_threshold=0.9, min_threshold=0.6, 
         contrastive_start_ratio=0.5, target_recall_ratio=0.7,
         use_drug_target=False, data_dir=None, output_dir='picture',
         learning_rate=0.001, dropout=0.2, hidden_dims=None,
         use_esm=True, esm_model="esm2_t33_650M_UR50D",
         use_cross_attention=False):
    """
    main function, receive parameters and run test
    
    parameters:
        dataset_type: synthetic dataset type, 'moons' or 'circles'
        n_samples: synthetic dataset sample number
        noise: synthetic dataset noise level
        n_epochs: training epochs
        batch_size: batch size
        initial_threshold: initial confidence threshold
        min_threshold: minimum confidence threshold
        contrastive_start_ratio: start contrastive learning remaining sample ratio
        target_recall_ratio: target ratio after sample recall
        use_drug_target: whether to use drug-target dataset
        data_dir: drug-target dataset directory
        output_dir: output directory, for saving visualization results
        learning_rate: learning rate
        dropout: Dropout rate
        hidden_dims: hidden layer dimension list
        use_esm: whether to use ESM2 model to extract protein features
        esm_model: ESM2 model name
    """
    # create picture save directory
    os.makedirs(output_dir, exist_ok=True)
    
    if use_drug_target:
        if data_dir is None:
            raise ValueError("when using drug-target dataset, data_dir must be provided")
        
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
        
        print(f"drug-target dataset loaded:")
        print(f"  training set: {len(train_dataset)} samples")
        print(f"  validation set: {len(val_dataset)} samples")
        print(f"  test set: {len(test_dataset)} samples")
        print(f"  feature extraction: {'ESM2 (' + esm_model + ')' if use_esm else 'traditional amino acid composition'}")
        print(f"  cross attention: {'enabled' if use_cross_attention else 'disabled'}")
    else:
        # create synthetic dataset
        train_dataset = SyntheticDataset(n_samples=n_samples, noise=noise, dataset_type=dataset_type)
        val_dataset = None
        test_dataset = None
        
        # create simple neural network model
        model = SimpleNN(input_dim=2, hidden_dim=32).to(device)
        
        print(f"synthetic dataset created ({dataset_type}):")
        print(f"  sample number: {n_samples}")
        print(f"  noise level: {noise}")
    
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
    history = train_model(
        model, 
        train_dataset, 
        sample_manager,
        n_epochs=n_epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        contrastive_start_ratio=contrastive_start_ratio,
        device=device,
        val_dataset=val_dataset
    )
    
    # visualize training process
    visualize_training_process(model, train_dataset, sample_manager, history, output_dir=output_dir)
    
    # if test set is provided, evaluate final model performance
    if test_dataset is not None:
        criterion = nn.CrossEntropyLoss()
        test_loss, test_accuracy, test_auc, _, _, test_aupr, _, _, test_f1 = evaluate_model(model, test_dataset, criterion, device, batch_size)
        
        # determine dataset name
        if use_drug_target:
            # extract dataset name from data_dir path
            path_parts = data_dir.replace('\\', '/').strip('/').split('/')
            # dataset name is usually bindingdb, biosnap, celegans, human, etc.
            dataset_names = ["bindingdb", "biosnap", "celegans", "human"]
            dataset_name = "unknown dataset"
            for part in path_parts:
                if part.lower() in dataset_names:
                    dataset_name = part
                    break
            
            # add split method information (if exists)
            if len(path_parts) > 1 and path_parts[-1] in ["random", "cold", "cluster"]:
                dataset_name += f"/{path_parts[-1]}"
        else:
            dataset_name = dataset_type
            
        print(f"\nfinal test set performance (dataset: {dataset_name}):")
        print(f"  test loss: {test_loss:.4f}")
        print(f"  test accuracy: {test_accuracy:.4f}")
        print(f"  test AUC: {test_auc:.4f}")
        print(f"  test AUPR: {test_aupr:.4f}")
        print(f"  test F1: {test_f1:.4f}")
        
        # output training parameters information
        print(f"\ntraining parameters:")
        print(f"  training epochs: {n_epochs}")
        print(f"  batch size: {batch_size}")
        print(f"  initial confidence threshold: {initial_threshold}")
        print(f"  min confidence threshold: {min_threshold}")
        print(f"  contrastive learning start ratio: {contrastive_start_ratio}")
        print(f"  target recall ratio: {target_recall_ratio}")
        if use_esm:
            print(f"  protein feature extraction: ESM2 ({esm_model})")
        if use_cross_attention:
            print(f"  feature fusion method: cross attention")
    
    print(f"training completed, visualization results saved in {output_dir} folder.")
    
    return model, history

# CLIP framework related components
class ModalityProjector(nn.Module):
    """
    drug/protein modality projector, used in CLIP framework
    project features to shared semantic space and L2 normalize
    """
    def __init__(self, input_dim, projection_dim):
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(input_dim, projection_dim*2),
            nn.BatchNorm1d(projection_dim*2),
            nn.ReLU(),
            nn.Linear(projection_dim*2, projection_dim)
        )
    
    def forward(self, x):
        projected = self.projector(x)
        return F.normalize(projected, dim=1)  # L2 normalization

# CLIP enhanced drug-target interaction prediction model
class CLIPDrugTargetNN(nn.Module):
    def __init__(self, input_dim=1024, hidden_dims=[512, 256, 128], dropout_rate=0.2, 
                 use_cross_attention=False, projection_dim=128, clip_temperature=0.07):
        """
        drug-target interaction prediction model based on CLIP framework
        
        parameters:
            input_dim: input feature dimension
            hidden_dims: hidden layer dimension list
            dropout_rate: Dropout rate
            use_cross_attention: whether to use cross attention
            projection_dim: CLIP projection space dimension
            clip_temperature: CLIP similarity temperature parameter
        """
        super(CLIPDrugTargetNN, self).__init__()
        
        self.use_cross_attention = use_cross_attention
        self.input_dim = input_dim
        
        # split drug and target feature dimension
        self.feature_dim = input_dim // 2
        
        # original cross attention module (optional)
        # if use_cross_attention:
        #     self.cross_attention = CrossAttention(
        #         drug_dim=self.feature_dim, 
        #         target_dim=self.feature_dim, 
        #         hidden_dim=min(128, self.feature_dim),
        #         num_heads=min(8, self.feature_dim // 16)
        #     )
        
        # CLIP projector
        self.drug_projector = ModalityProjector(self.feature_dim, projection_dim)
        self.protein_projector = ModalityProjector(self.feature_dim, projection_dim)
        
        # learnable temperature parameter
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / clip_temperature))
        
        # original classifier network
        layers = []
        layers.append(nn.Linear(input_dim, hidden_dims[0]))
        layers.append(nn.BatchNorm1d(hidden_dims[0]))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(dropout_rate))
        
        for i in range(len(hidden_dims) - 1):
            layers.append(nn.Linear(hidden_dims[i], hidden_dims[i + 1]))
            layers.append(nn.BatchNorm1d(hidden_dims[i + 1]))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
        
        layers.append(nn.Linear(hidden_dims[-1], 2))
        self.classifier = nn.Sequential(*layers)
        
        # attention weights
        self.attention_weights = None
    
    def forward(self, x):
        batch_size = x.size(0)
        
        # split drug and target features
        drug_features = x[:, :self.feature_dim]
        target_features = x[:, self.feature_dim:]
        
        # save original features for return
        original_drug = drug_features
        original_target = target_features
        
        # if use cross attention, apply feature fusion
        if self.use_cross_attention:
            enhanced_drug, enhanced_target, drug_attn, target_attn = self.cross_attention(
                drug_features, target_features
            )
            
            # save attention weights for visualization
            self.attention_weights = {
                'drug_to_target': drug_attn,
                'target_to_drug': target_attn
            }
            
            # update features
            drug_features = enhanced_drug
            target_features = enhanced_target
        
        # recombine features for classifier
        combined_features = torch.cat([drug_features, target_features], dim=1)
        
        # CLIP projection and similarity calculation
        drug_embed = self.drug_projector(original_drug)  # use original features, avoid cross attention interference
        protein_embed = self.protein_projector(original_target)
        
        # calculate scaled cosine similarity
        logit_scale = self.logit_scale.exp()
        similarity = logit_scale * (drug_embed @ protein_embed.t())
        
        # predict through classifier
        logits = self.classifier(combined_features)
        
        return {
            'logits': logits,           # classification prediction
            'similarity': similarity,    # drug-protein similarity matrix
            'drug_embed': drug_embed,    # drug CLIP embedding
            'protein_embed': protein_embed,  # protein CLIP embedding
            'combined_features': combined_features  # combined features for classification
        }
    
    def compute_clip_loss(self, similarity, labels=None):
        """
        calculate CLIP contrastive loss
        Args:
            similarity: similarity matrix
            labels: if provided, used to calculate supervised CLIP loss
        """
        batch_size = similarity.size(0)
        
        if labels is not None and batch_size > 1:
            # supervised version: positive samples are pairs with label 1
            pos_mask = labels.float()
            neg_mask = 1 - pos_mask
            
            # calculate contrastive loss of positive and negative samples
            pos_sim = similarity * pos_mask
            neg_sim = similarity * neg_mask + -1e9 * pos_mask  # mask positive samples
            
            # for each drug, find the most similar negative target
            neg_sim_max, _ = neg_sim.max(dim=1, keepdim=True)
            
            # for each drug, find all positive target samples
            pos_sim_sum = pos_sim.sum(dim=1, keepdim=True)
            pos_sim_count = pos_mask.sum(dim=1, keepdim=True)
            pos_sim_avg = pos_sim_sum / (pos_sim_count + 1e-8)
            
            # calculate supervised contrastive loss
            loss_drug = torch.mean(F.relu(neg_sim_max - pos_sim_avg + 0.1))
            
            # for each target, perform the same operation
            neg_sim_max, _ = neg_sim.max(dim=0, keepdim=True)
            pos_sim_sum = pos_sim.sum(dim=0, keepdim=True)
            pos_sim_count = pos_mask.sum(dim=0, keepdim=True)
            pos_sim_avg = pos_sim_sum / (pos_sim_count + 1e-8)
            
            loss_protein = torch.mean(F.relu(neg_sim_max - pos_sim_avg + 0.1))
            
            return (loss_drug + loss_protein) / 2
        else:
            # standard CLIP loss: assume diagonal is positive samples (batch-internal matching)
            labels = torch.arange(batch_size, device=similarity.device)
            loss_drug = F.cross_entropy(similarity, labels)
            loss_protein = F.cross_entropy(similarity.t(), labels)
            
            return (loss_drug + loss_protein) / 2

# evaluate function for CLIP model
def evaluate_model_with_clip(model, dataset, criterion, device, batch_size=64):
    """evaluate performance of CLIP model"""
    from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score, f1_score
    
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    running_loss = 0.0
    correct = 0
    total = 0
    
    all_probs = []
    all_labels = []
    all_preds = []
    
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            outputs = model(X)
            
            # handle different output formats
            if isinstance(outputs, dict):
                logits = outputs['logits']
            else:
                logits = outputs
                
            loss = criterion(logits, y)
            
            running_loss += loss.item()
            
            probs = torch.softmax(logits, dim=1)
            all_probs.append(probs[:, 1].cpu().numpy())  # get probability of positive class
            all_labels.append(y.cpu().numpy())
            
            _, predicted = torch.max(logits.data, 1)
            all_preds.append(predicted.cpu().numpy())
            total += y.size(0)
            correct += (predicted == y).sum().item()
    
    # calculate average loss and accuracy
    avg_loss = running_loss / len(loader)
    accuracy = correct / total
    
    # merge all batch results
    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)
    all_preds = np.concatenate(all_preds)
    
    # calculate ROC curve and AUC
    fpr, tpr, _ = roc_curve(all_labels, all_probs)
    roc_auc = auc(fpr, tpr)
    
    # calculate PR curve and AUPR
    precision, recall, _ = precision_recall_curve(all_labels, all_probs)
    aupr = average_precision_score(all_labels, all_probs)
    
    # calculate F1 score
    f1 = f1_score(all_labels, all_preds)
    
    return avg_loss, accuracy, roc_auc, fpr, tpr, aupr, precision, recall, f1

if __name__ == "__main__":
    main()
