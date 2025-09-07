from torch.optim import lr_scheduler
import torch
import torch.nn as nn
from torch import optim
import os
import time
import warnings
import numpy as np

# Import TILDE-Q loss function
from loss.tildeq_loss import tildeq_loss

from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, adjust_learning_rate, visual, save_to_csv, visual_weights
from utils.metrics import metric

warnings.filterwarnings('ignore')


class Exp_Long_Term_Forecast(Exp_Basic):
    """
    Experiment class for long-term time series forecasting, integrating wavelet decomposition,
    KAN (Kolmogorov-Arnold Network) optimization, and optional TILDE-Q loss for enhanced performance.
    """
    def __init__(self, args):
        super(Exp_Long_Term_Forecast, self).__init__(args)
        # Validate wavelet parameters upon initialization
        self._validate_wavelet_params()
        # Validate TILDE-Q loss hyperparameters
        self._validate_tildeq_params()

    def _validate_wavelet_params(self):
        """
        Validates the reasonableness of wavelet-related hyperparameters, ensuring compatibility
        with the MODWT decomposition module. Checks for supported wavelet types and valid decomposition levels.
        """
        valid_wavelets = ['db4', 'sym5', 'coif3', 'haar']
        if self.args.wavelet not in valid_wavelets:
            raise ValueError(f"Unsupported wavelet type: {self.args.wavelet}, available options: {valid_wavelets}")
        
        if self.args.wavelet_levels < 1:
            raise ValueError(f"Wavelet decomposition levels must be at least 1, got: {self.args.wavelet_levels}")

    def _validate_tildeq_params(self):
        """
        Validates hyperparameters for TILDE-Q loss to ensure numerical stability, 
        enforcing constraints on alpha (balance factor) and gamma (amplitude weight).
        """
        if hasattr(self.args, 'use_tildeq') and self.args.use_tildeq:
            if not (0 <= self.args.tildeq_alpha <= 1):
                raise ValueError(f"TILDE-Q alpha must be in [0,1], got: {self.args.tildeq_alpha}")
            
            if self.args.tildeq_gamma < 0:
                raise ValueError(f"TILDE-Q gamma cannot be negative, got: {self.args.tildeq_gamma}")

    def _build_model(self):
        """
        Constructs the forecasting model, with special initialization for KAN weights 
        to emphasize high-frequency components if specified. Supports multi-GPU parallelism.
        """
        model = self.model_dict[self.args.model].Model(self.args).float()
        
        # Initialize KAN weights with potential high-frequency bias
        if hasattr(model, 'initialize_kan_weights'):
            high_freq_bias = getattr(self.args, 'high_freq_kan_bias', 2)
            model.initialize_kan_weights(high_freq_bias=high_freq_bias)
            
        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        """
        Retrieves dataset and data loader for training, validation, or testing, 
        using the specified data provider.
        """
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        """
        Configures optimizer with differential learning rates: higher rates for high-frequency KAN parameters
        to enhance non-linear pattern learning in wavelet coefficients.
        """
        kan_params = []
        other_params = []
        for name, param in self.model.named_parameters():
            if 'kan' in name.lower() and 'high_freq' in name.lower():
                kan_params.append(param)
            else:
                other_params.append(param)
        
        model_optim = optim.Adam([
            {'params': kan_params, 'lr': self.args.learning_rate * 1.5},  # 50% higher LR for high-frequency KAN params
            {'params': other_params, 'lr': self.args.learning_rate}
        ])
        return model_optim

    def _select_criterion(self):
        """
        Selects loss function: TILDE-Q loss (if enabled) for joint amplitude-phase optimization,
        or traditional L1/L2 loss based on dataset characteristics.
        """
        if hasattr(self.args, 'use_tildeq') and self.args.use_tildeq:
            def criterion(outputs, targets):
                return tildeq_loss(
                    outputs, 
                    targets, 
                    alpha=self.args.tildeq_alpha, 
                    gamma=self.args.tildeq_gamma
                )
            return criterion
        else:
            # Original loss selection logic
            if self.args.data == 'PEMS':
                return nn.L1Loss()  # L1 loss preferred for traffic data
            else:
                return nn.MSELoss()

    def vali(self, vali_data, vali_loader, criterion):
        """
        Performs model validation, computing average loss over validation data. 
        Supports inverse transformation for traffic data when using traditional loss functions.
        """
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                batch_x_mark = batch_x_mark.float().to(self.device) if batch_x_mark is not None else None
                batch_y_mark = batch_y_mark.float().to(self.device) if batch_y_mark is not None else None

                # Model forward pass
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(batch_x, batch_x_mark, None, batch_y_mark)
                else:
                    outputs = self.model(batch_x, batch_x_mark, None, batch_y_mark)

                # Extract prediction and target segments
                f_dim = -1 if self.args.features == 'MS' else 0
                pred = outputs[:, -self.args.pred_len:, f_dim:]
                true = batch_y[:, -self.args.pred_len:, f_dim:]

                # Compute loss (supports TILDE-Q and traditional losses)
                if self.args.data == 'PEMS' and not (hasattr(self.args, 'use_tildeq') and self.args.use_tildeq):
                    # Inverse transform for traffic data (skipped for TILDE-Q)
                    B, T, C = pred.shape
                    pred = vali_data.inverse_transform(pred.cpu().numpy().reshape(-1, C)).reshape(B, T, C)
                    true = vali_data.inverse_transform(true.cpu().numpy().reshape(-1, C)).reshape(B, T, C)
                    mae, _, _, _, _ = metric(pred, true)
                    total_loss.append(mae)
                else:
                    loss = criterion(pred, true)
                    total_loss.append(loss.item())

        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss

    def train(self, setting):
        """
        Main training loop: iterates over epochs, performs forward/backward passes, 
        adjusts learning rates via OneCycleLR, and implements early stopping based on validation loss.
        """
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        os.makedirs(path, exist_ok=True)

        time_now = time.time()
        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()

        # Learning rate scheduler optimized for KAN training dynamics
        scheduler = lr_scheduler.OneCycleLR(
            optimizer=model_optim,
            steps_per_epoch=train_steps,
            pct_start=self.args.pct_start,
            epochs=self.args.train_epochs,
            max_lr=[pg['lr'] for pg in model_optim.param_groups]
        )

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []
            self.model.train()
            epoch_time = time.time()

            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()

                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device) if batch_x_mark is not None else None
                batch_y_mark = batch_y_mark.float().to(self.device) if batch_y_mark is not None else None

                # Forward pass
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(batch_x, batch_x_mark, None, batch_y_mark)
                        f_dim = -1 if self.args.features == 'MS' else 0
                        outputs = outputs[:, -self.args.pred_len:, f_dim:]
                        batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                        loss = criterion(outputs, batch_y)
                        train_loss.append(loss.item())
                else:
                    outputs = self.model(batch_x, batch_x_mark, None, batch_y_mark)
                    f_dim = -1 if self.args.features == 'MS' else 0
                    outputs = outputs[:, -self.args.pred_len:, f_dim:]
                    batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                    loss = criterion(outputs, batch_y)
                    train_loss.append(loss.item())

                # Log training progress
                if (i + 1) % 100 == 0:
                    print(f"\titers: {i + 1}, epoch: {epoch + 1} | loss: {loss.item():.7f}")
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print(f'\tspeed: {speed:.4f}s/iter; left time: {left_time:.4f}s')
                    iter_count = 0
                    time_now = time.time()

                # Backward pass
                if self.args.use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    model_optim.step()

                scheduler.step()

            # Epoch summary
            print(f"Epoch: {epoch + 1} cost time: {time.time() - epoch_time:.2f}s")
            train_loss_avg = np.average(train_loss)
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            test_loss = self.vali(test_data, test_loader, criterion)

            print(f"Epoch: {epoch + 1}, Steps: {train_steps} | "
                  f"Train Loss: {train_loss_avg:.7f} | "
                  f"Vali Loss: {vali_loss:.7f} | "
                  f"Test Loss: {test_loss:.7f}")
            
            # Early stopping check
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            print(f'Current learning rate: {scheduler.get_last_lr()[0]:.8f}')

        # Load best model weights
        best_model_path = os.path.join(path, 'checkpoint.pth')
        self.model.load_state_dict(torch.load(best_model_path))
        return self.model

    def test(self, setting, test=0):
        """
        Evaluates the trained model on test data, computes forecasting metrics (MAE, MSE, etc.),
        and saves predictions/visualizations for further analysis.
        """
        test_data, test_loader = self._get_data(flag='test')
        if test:
            print('Loading best model for testing...')
            self.model.load_state_dict(torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint.pth')))

        # Setup result storage
        folder_path = f'./test_results/{setting}/'
        os.makedirs(folder_path, exist_ok=True)

        self.model.eval()
        preds = []
        trues = []
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device) if batch_x_mark is not None else None
                batch_y_mark = batch_y_mark.float().to(self.device) if batch_y_mark is not None else None

                # Model prediction
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(batch_x, batch_x_mark, None, batch_y_mark)
                else:
                    outputs = self.model(batch_x, batch_x_mark, None, batch_y_mark)

                # Extract prediction and target
                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:]

                # Store results
                preds.append(outputs.detach().cpu().numpy())
                trues.append(batch_y.detach().cpu().numpy())

                # Visualize sample predictions periodically
                if i % 20 == 0:
                    input_seq = batch_x.detach().cpu().numpy()
                    if test_data.scale and self.args.inverse:
                        input_seq = test_data.inverse_transform(input_seq.squeeze(0)).reshape(input_seq.shape)
                    
                    # Plot input + ground truth vs input + prediction
                    gt = np.concatenate((input_seq[0, :, -1], trues[-1][0, :, -1]), axis=0)
                    pd = np.concatenate((input_seq[0, :, -1], preds[-1][0, :, -1]), axis=0)
                    visual(gt, pd, os.path.join(folder_path, f'{i}.pdf'))

        # Aggregate results and compute metrics
        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        print(f'Test set shapes: {preds.shape}, {trues.shape}')

        # Inverse transformation for traffic data
        if self.args.data == 'PEMS':
            B, T, C = preds.shape
            preds = test_data.inverse_transform(preds.reshape(-1, C)).reshape(B, T, C)
            trues = test_data.inverse_transform(trues.reshape(-1, C)).reshape(B, T, C)

        # Save results and metrics
        result_folder = f'./results/{setting}/'
        os.makedirs(result_folder, exist_ok=True)
        
        mae, mse, rmse, mape, mspe = metric(preds, trues)
        print(f'Evaluation metrics: mse={mse:.4f}, mae={mae:.4f}, rmse={rmse:.4f}, mape={mape:.4f}, mspe={mspe:.4f}')

        # Log results
        with open("result_long_term_forecast.txt", 'a') as f:
            f.write(f'{setting}\n')
            f.write(f'mse:{mse}, mae:{mae}, rmse:{rmse}, mape:{mape}, mspe:{mspe}\n\n')

        np.save(os.path.join(result_folder, 'metrics.npy'), np.array([mae, mse, rmse, mape, mspe]))
        np.save(os.path.join(result_folder, 'pred.npy'), preds)
        np.save(os.path.join(result_folder, 'true.npy'), trues)
        return