export CUDA_VISIBLE_DEVICES=0

model_name=MODWKAN

seq_len=96
iteration_layers=2
wavelet_levels=4
base_kan_order=1
wavelet='haar'

kan_drop_type=dropkanpa
kan_drop_prob=0.2
learning_rate=0.005
d_model=16
d_ff=32 
train_epochs=30
patience=10

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path  ./dataset/weather/ \
  --data_path weather.csv \
  --model_id weather_$seq_len'_'192 \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len $seq_len \
  --label_len 0 \
  --pred_len 192 \
  --iteration_layers $iteration_layers \
  --enc_in 21 \
  --c_out 21 \
  --des 'Exp' \
  --itr 1 \
  --d_model $d_model \
  --d_ff $d_ff \
  --learning_rate $learning_rate \
  --train_epochs $train_epochs \
  --patience $patience \
  --batch_size 256 \
  --wavelet_levels $wavelet_levels \
  --base_kan_order $base_kan_order \
  --wavelet $wavelet \
  --kan_drop_type $kan_drop_type \
  --kan_drop_prob $kan_drop_prob \
    
