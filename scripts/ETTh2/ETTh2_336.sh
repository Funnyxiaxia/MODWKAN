export CUDA_VISIBLE_DEVICES=0

model_name=MODWKAN

seq_len=96
iteration_layers=2
wavelet_levels=3
base_kan_order=0
wavelet='haar'

kan_drop_type=dropkanpa
kan_drop_prob=0.25
learning_rate=0.01
d_model=16
d_ff=32 
train_epochs=30
patience=10

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path  ./dataset/ETT-small/ \
  --data_path ETTh2.csv \
  --model_id ETTh2_$seq_len'_'336 \
  --model $model_name \
  --data ETTh2 \
  --features M \
  --seq_len $seq_len \
  --label_len 0 \
  --pred_len 336 \
  --iteration_layers $iteration_layers \
  --enc_in 7 \
  --c_out 7 \
  --des 'Exp' \
  --itr 1 \
  --d_model $d_model \
  --d_ff $d_ff \
  --learning_rate $learning_rate \
  --train_epochs $train_epochs \
  --patience $patience \
  --batch_size 128 \
  --wavelet_levels $wavelet_levels \
  --base_kan_order $base_kan_order \
  --wavelet $wavelet \
  --kan_drop_type $kan_drop_type \
  --kan_drop_prob $kan_drop_prob \
    