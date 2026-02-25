import os
import sys
import warnings
import numpy as np
import inspect
import importlib
import random
import pandas as pd

#---->
from optimizers import create_optimizer
from losses import create_loss
from utils.utils import NLLSurvLoss, CrossEntropySurvLoss, cox_log_rank, _predictions_to_pycox, CoxSurvLoss
from sksurv.metrics import concordance_index_censored
# from pycox.evaluation import EvalSurv
from sklearn.utils import resample


#---->
import torch
import torch.nn as nn
import torch.nn.functional as F

#---->
import pytorch_lightning as pl



import os
import sys
import warnings
import numpy as np
import inspect
import importlib
import random
import pandas as pd

#---->

from sksurv.metrics import concordance_index_censored
# from pycox.evaluation import EvalSurv
from sklearn.utils import resample


#---->
import torch
import torch.nn as nn
import torch.nn.functional as F

#---->
import pytorch_lightning as pl

from colorama import Fore, Style, init


def loss_reg_l1(coef=0.00001):
    print('[setup] L1 loss with coef={}'.format(coef))
    coef = .0 if coef is None else coef
    def func(model_params):
        if coef <= 1e-8:
            return 0.0
        else:
            return coef * sum([torch.abs(W).sum() for W in model_params])
    return func

# Initialize colorama for colored terminal output
init(autoreset=True)

class ModelInterfaceProg(pl.LightningModule):

    # ---->init
    def __init__(self, model, loss, optimizer, **kargs):
        super(ModelInterfaceProg, self).__init__()
        self.save_hyperparameters()
        self.load_model()
        self.loss = NLLSurvLoss(loss.alpha_surv)
        self.optimizer = optimizer
        self.n_classes = model.n_classes
        self.log_path = kargs['log']

        self.training_step_outputs = []
        self.val_step_outputs = []
        self.test_step_outputs = []

        # Print initialization information
        print(Fore.CYAN + "═" * 80)
        print(f"{Fore.GREEN}Model initialized: {Fore.YELLOW}ModelInterfaceProg{Style.RESET_ALL}")
        print(f"  Loss: {Fore.BLUE}NLLSurvLoss(alpha={loss.alpha_surv}){Style.RESET_ALL}")
        print(f"  Model: {Fore.BLUE}{model.name}{Style.RESET_ALL}")
        print(f"  Log path: {Fore.BLUE}{self.log_path}{Style.RESET_ALL}")
        print(Fore.CYAN + "═" * 80)

    def training_step(self, batch, batch_idx):
        if len(batch) == 4:
            data_WSI, label, event_time, c = batch
            results_dict = self.model(data=data_WSI)
        else:
            sample, survival = batch
            label = survival[0][0].unsqueeze(0)
            event_time = survival[0][1].unsqueeze(0)
            c = survival[0][2].unsqueeze(0)
            results_dict = self.model(data=sample)

        hazards = results_dict['hazards']
        S = results_dict['S']
        Y_hat = results_dict['Y_hat']

        # ---->calculate loss
        loss = self.loss(hazards=hazards, S=S, Y=label.long(), c=c)

        if 'link_loss' in results_dict:
            # 3. 获取辅助损失
            L_link = results_dict['link_loss']
            L_ent = results_dict['ent_loss']

            # 5. 计算总损失
            loss = loss + L_link + L_ent #(lambda_link * x) + (lambda_ent * L_ent)
        elif 'concept_loss' in results_dict:
            loss = loss + results_dict['concept_loss']

        self.training_step_outputs.append({
            'loss': loss.item(),
            'Y_hat': Y_hat,
            'label': label,
            'S': S
        })
        return loss

    def on_train_epoch_end(self):
        current_epoch = self.current_epoch + 1
        training_step_outputs = self.training_step_outputs

        # Calculate average loss
        all_losses = [x['loss'] for x in training_step_outputs]
        avg_loss = np.mean(all_losses)

        # Log metrics
        self.log('train_loss', avg_loss, on_epoch=True, logger=True)

        # Beautified output
        print(Fore.CYAN + "═" * 80)
        print(Fore.GREEN + f"【TRAINING RESULTS】- Epoch: {Fore.YELLOW}{current_epoch}{Style.RESET_ALL}")
        print(f"  Average Loss: {Fore.YELLOW}{avg_loss:.4f}{Style.RESET_ALL}")
        print(f"  Samples: {Fore.BLUE}{len(training_step_outputs)}{Style.RESET_ALL}")
        print(Fore.CYAN + "═" * 80)

        self.training_step_outputs = []

    def validation_step(self, batch, batch_idx):
        if len(batch) == 4:
            data_WSI, label, event_time, c = batch
            results_dict = self.model(data=data_WSI)
        else:
            sample, survival = batch
            label = survival[0][0].unsqueeze(0)
            event_time = survival[0][1].unsqueeze(0)
            c = survival[0][2].unsqueeze(0)
            results_dict = self.model(data=sample)

        hazards = results_dict['hazards']
        S = results_dict['S']
        Y_hat = results_dict['Y_hat']

        loss = self.loss(hazards=hazards, S=S, Y=label.long(), c=c)
        risk = -torch.sum(S, dim=1).cpu().item()
        self.val_step_outputs.append({
            'loss': loss.item(),
            'risk': risk,
            'censorship': c.item(),
            'event_time': event_time.item()
        })
        return {'val_loss': loss}

    def on_validation_epoch_end(self):
        current_epoch = self.current_epoch + 1
        val_step_outputs = self.val_step_outputs
        all_val_loss = np.stack([x['loss'] for x in val_step_outputs])
        all_risk_scores = np.stack([x['risk'] for x in val_step_outputs])
        all_censorships = np.stack([x['censorship'] for x in val_step_outputs])
        all_event_times = np.stack([x['event_time'] for x in val_step_outputs])

        # Calculate metrics
        mean_loss = np.mean(all_val_loss)
        c_index = concordance_index_censored(
            (1 - all_censorships).astype(bool),
            all_event_times,
            all_risk_scores,
            tied_tol=1e-08
        )[0]
        pvalue_pred = cox_log_rank(all_risk_scores, (1 - all_censorships), all_event_times)

        # Log metrics
        self.log('val_loss', mean_loss, prog_bar=True, on_epoch=True, logger=True)
        self.log('c_index', c_index, prog_bar=True, on_epoch=True, logger=True)
        self.log('p_value', pvalue_pred, prog_bar=True, on_epoch=True, logger=True)

        # Calculate events and censored counts
        events_count = np.sum((1 - all_censorships).astype(bool))
        censored_count = np.sum(all_censorships.astype(bool))

        # Beautified output
        print(Fore.CYAN + "═" * 80)
        print(Fore.MAGENTA + f"【VALIDATION RESULTS】- Epoch: {Fore.YELLOW}{current_epoch}{Style.RESET_ALL}")
        print(f"  Val Loss:    {Fore.YELLOW}{mean_loss:.4f}{Style.RESET_ALL}")
        print(f"  C-Index:     {Fore.YELLOW}{c_index:.4f}{Style.RESET_ALL}")
        print(f"  P-Value:     {Fore.YELLOW}{pvalue_pred:.6f}{Style.RESET_ALL}")
        print(
            f"  Data:        {Fore.BLUE}{len(all_risk_scores)} samples ({events_count} events, {censored_count} censored){Style.RESET_ALL}")
        print(Fore.CYAN + "═" * 80)

        self.val_step_outputs = []

    def configure_optimizers(self):
        optimizer = create_optimizer(self.optimizer, self.model)
        return [optimizer]

    def test_step(self, batch, batch_idx):
        if len(batch) == 4:
            data_WSI, label, event_time, c = batch
            results_dict = self.model(data=data_WSI)
        else:
            sample, survival = batch
            label = survival[0][0].unsqueeze(0)
            event_time = survival[0][1].unsqueeze(0)
            c = survival[0][2].unsqueeze(0)
            results_dict = self.model(data=sample)

        hazards = results_dict['hazards']
        S = results_dict['S']
        Y_hat = results_dict['Y_hat']

        risk = -torch.sum(S, dim=1).cpu().item()

        self.test_step_outputs.append({
            'risk': risk,
            'censorship': c.item(),
            'event_time': event_time.item(),
            'S': S.cpu().detach() if 'S' in results_dict else None
        })

    def on_test_epoch_end(self):
        test_step_outputs = self.test_step_outputs
        all_risk_scores = np.stack([x['risk'] for x in test_step_outputs])
        all_censorships = np.stack([x['censorship'] for x in test_step_outputs])
        all_event_times = np.stack([x['event_time'] for x in test_step_outputs])

        # Check if S values exist in outputs
        has_properties = all(x['S'] is not None for x in test_step_outputs)
        if has_properties:
            all_properties = torch.cat([x['S'] for x in test_step_outputs]).cpu().detach()
        else:
            all_properties = None

        # Calculate metrics
        c_index = concordance_index_censored(
            (1 - all_censorships).astype(bool),
            all_event_times,
            all_risk_scores,
            tied_tol=1e-08
        )[0]
        pvalue_pred = cox_log_rank(all_risk_scores, (1 - all_censorships), all_event_times)

        # Calculate events and censored counts
        events_count = np.sum((1 - all_censorships).astype(bool))
        censored_count = np.sum(all_censorships.astype(bool))

        # Beautified initial output
        print(Fore.CYAN + "═" * 80)
        print(Fore.RED + "【TEST RESULTS】" + Style.RESET_ALL)
        print(f"  C-Index:     {Fore.YELLOW}{c_index:.4f}{Style.RESET_ALL}")
        print(f"  P-Value:     {Fore.YELLOW}{pvalue_pred:.6f}{Style.RESET_ALL}")
        print(
            f"  Data:        {Fore.BLUE}{len(all_risk_scores)} samples ({events_count} events, {censored_count} censored){Style.RESET_ALL}")
        print(Fore.CYAN + "═" * 80)

        # ---->bootstrap analysis
        print(Fore.BLUE + f"Running bootstrap analysis ({Fore.YELLOW}1000 iterations{Fore.BLUE})..." + Style.RESET_ALL)
        n = 1000
        skipped = 0
        boot_c_index = []

        from tqdm import tqdm
        for i in tqdm(range(n), desc="Bootstrap Progress", ncols=100, colour="green"):
            boot_ids = resample(np.arange(len(all_risk_scores)), replace=True)
            risk_scores = all_risk_scores[boot_ids]
            censorships = all_censorships[boot_ids]
            event_times = all_event_times[boot_ids]

            if has_properties:
                properties = all_properties[boot_ids]

            # When running samples with small number of patients, sometimes there are no admissible pairs
            try:
                c_index_buff = concordance_index_censored(
                    (1 - censorships).astype(bool),
                    event_times,
                    risk_scores,
                    tied_tol=1e-08
                )[0]
                boot_c_index.append(c_index_buff)
            except ZeroDivisionError as error:
                err = error
                skipped += 1
                continue

        if skipped > 0:
            warnings.warn(f'Skipped {skipped} bootstraps ({err}).')

        # ---->Calculate confidence intervals
        c_index_differences = sorted([x - c_index for x in boot_c_index])
        c_index_percent = np.percentile(c_index_differences, [2.5, 97.5])
        c_index_low, c_index_high = tuple(round(c_index + x, 4) for x in [c_index_percent[0], c_index_percent[1]])

        # Bootstrap results output
        print(Fore.CYAN + "═" * 80)
        print(Fore.BLUE + "【BOOTSTRAP RESULTS】" + Style.RESET_ALL)
        print(f"  C-Index CI:  {Fore.YELLOW}{c_index_low} - {c_index_high}{Style.RESET_ALL}  (95% confidence interval)")
        if skipped > 0:
            print(f"  Warning:     {Fore.RED}Skipped {skipped} bootstraps due to insufficient data{Style.RESET_ALL}")
        print(Fore.CYAN + "═" * 80)

        # ---->Save results
        print(f"{Fore.GREEN}Saving results to: {Fore.BLUE}{self.log_path}{Style.RESET_ALL}")

        # Create log directory if it doesn't exist
        os.makedirs(self.log_path, exist_ok=True)

        # Save metrics as CSV
        metrics_dict = {
            'c_index': c_index,
            'c_index_high': c_index_high,
            'c_index_low': c_index_low,
            'p_value': pvalue_pred,
            'samples': len(all_risk_scores),
            'events': events_count,
            'censored': censored_count
        }
        result = pd.DataFrame(list(metrics_dict.items()), columns=['Metric', 'Value'])
        result.to_csv(os.path.join(self.log_path, 'result.csv'), index=False)

        # Also save as a more readable format
        pd.DataFrame([metrics_dict]).to_csv(os.path.join(self.log_path, 'metrics.csv'), index=False)

        # ---->Save the risk scores, censorships, and event times
        np.savez(os.path.join(self.log_path, 'all_risk_scores.npz'), all_risk_scores)
        np.savez(os.path.join(self.log_path, 'all_censorships.npz'), all_censorships)
        np.savez(os.path.join(self.log_path, 'all_event_times.npz'), all_event_times)

        # Also save as CSV for easier access
        survival_df = pd.DataFrame({
            'risk_score': all_risk_scores,
            'censorship': all_censorships,
            'event_time': all_event_times
        })
        survival_df.to_csv(os.path.join(self.log_path, 'survival_data.csv'), index=False)

        print(f"{Fore.GREEN}Results saved successfully.{Style.RESET_ALL}")
        print(Fore.CYAN + "═" * 80)

        self.test_step_outputs = []

    def load_model(self):
        name = self.hparams.model.name
        # Convert snake_case to CamelCase for class name
        if '_' in name:
            camel_name = ''.join([i.capitalize() for i in name.split('_')])
        else:
            camel_name = name
        try:
            Model = getattr(importlib.import_module(f'models.{name}.{name}'), camel_name)
            print(f"{Fore.GREEN}Model loaded successfully: {Fore.CYAN}{camel_name}{Style.RESET_ALL}")
        except Exception as e:
            print(f"{Fore.RED}Error loading model: {str(e)}{Style.RESET_ALL}")
            raise ValueError('Invalid Module File Name or Invalid Class Name!')
        self.model = self.instancialize(Model)
        pass

    def instancialize(self, Model, **other_args):
        """ Instancialize a model using the corresponding parameters
            from self.hparams dictionary. You can also input any args
            to overwrite the corresponding value in self.hparams.
        """
        class_args = inspect.getfullargspec(Model.__init__).args[1:]
        inkeys = self.hparams.model.keys()
        args1 = {}
        for arg in class_args:
            if arg in inkeys:
                args1[arg] = getattr(self.hparams.model, arg)
        args1.update(other_args)
        return Model(**args1)