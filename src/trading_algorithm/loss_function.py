import torch
from torch import nn
import torch.nn.functional as F

def penalty_1(predict_tensor: torch.Tensor, target_tensor: torch.Tensor, max_predict_date: int):
    eps = 1e-5

    target_last_close = target_tensor[:, 3:4 , max_predict_date - 1] # Close price Last date
    target_first_open = target_tensor[:, :1 , 0] # Open Price First date

    predict_last_close = predict_tensor[:, 3:4 , max_predict_date - 1]
    predict_first_open = predict_tensor[:, :1 , 0]


    diff = (target_last_close - target_first_open) * (predict_last_close - predict_first_open)

    n_loss = diff + eps
    abs_loss = torch.abs(diff) + eps

    return 1 - torch.mean(n_loss / abs_loss)

def penalty_2(predict_tensor: torch.Tensor, target_tensor: torch.Tensor):
    min_predict_price = torch.min(predict_tensor[:, 2:3 ,:])
    min_target_price = torch.min(target_tensor[:, 2:3 ,:])

    first_date_p_lowest_price = predict_tensor[:, :1, 0]
    first_date_t_lowest_price = target_tensor[:, :1, 0]

    abs_loss = torch.pow ((min_target_price / first_date_t_lowest_price) - (min_predict_price / first_date_p_lowest_price), 2)

    return torch.mean(100 * abs_loss)

def penalty_3(predict_tensor: torch.Tensor, target_tensor: torch.Tensor):
    max_predict_price = torch.max(predict_tensor[:, 1:2 ,:])
    max_target_price = torch.max(target_tensor[:, 1:2 ,:])

    first_date_p_lowest_price = predict_tensor[:, :1, 0]
    first_date_t_lowest_price = target_tensor[:, :1, 0]

    abs_loss = torch.pow ((max_target_price / first_date_t_lowest_price) - (max_predict_price / first_date_p_lowest_price), 2)

    return torch.mean(100 * abs_loss)


def penalty_4(predict_tensor: torch.Tensor):
    p_open_price = torch.min(predict_tensor[:, 0:1 ,:])
    p_high_price = torch.min(predict_tensor[:, 1:2 ,:])
    p_low_price = torch.min(predict_tensor[:, 2:3 ,:])
    p_close_price = torch.min(predict_tensor[:, 3:4 ,:])

    relu_loss_sum = ((torch.relu(p_open_price - p_high_price) + torch.relu(p_close_price - p_high_price) +
                     torch.relu(p_low_price - p_high_price) + torch.relu(p_low_price - p_open_price)) +
                     torch.relu(p_low_price - p_close_price))

    return torch.mean(relu_loss_sum)

def time_series_loss(predict_tensor: torch.Tensor, target: torch.Tensor, max_predict_date: int):
    penalty_1_loss =  penalty_1(predict_tensor, target, max_predict_date)
    penalty_2_loss = penalty_2(predict_tensor, target)
    penalty_3_loss = penalty_3(predict_tensor, target)
    penalty_4_loss = penalty_4(predict_tensor)

    print('penalty_1_loss', penalty_1_loss)
    print('penalty_2_loss', penalty_2_loss)
    print('penalty_3_loss', penalty_3_loss)
    print('penalty_4_loss', penalty_4_loss)

