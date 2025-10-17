import pickle

model_file = '/home/zhuzhoufan/zhaoyingbo/金融计量/results/all/model_ld1_yzscore14_xzscore14.pkl'

with open(model_file, 'rb') as f:
    model = pickle.load(f)
    
print(model.get_params)  # 输出模型的参数