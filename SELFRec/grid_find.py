from SELFRec import SELFRec
from util.conf import ModelConf
import time
"""
    1.修改data_my 数据集名称
    2.修改model_my 模型名称
"""
data_name = ["Beauty","yelp2018_min","Office_Products","amazon_book_min"]
data_my = data_name[1]
#不包含XSimGCL
model_name = ["XSimGCL","SimGCL","DirectAU","NCL","SGL","BUIR","SelfCF","LightGCN","MF"]

model_my = model_name[6]


# for data_my in data_name:
"""
    独有参数查找
"""
# for model_my in  ["SimGCL","DirectAU","SGL","BUIR","SelfCF","LightGCN","MF"]:
#
#
#     s = time.time()
#     conf = ModelConf('./conf/' + model_my + '.conf')
#     conf.config['training.set'] = './dataset/'+data_my+'/train.txt'
#     conf.config['val.set'] = './dataset/'+data_my+'/val.txt'
#     conf.config['test.set'] = './dataset/'+data_my+'/test.txt'
#     conf.config['name'] = data_my
#     conf.config['model.name'] = model_my
#
#     #XSimGCL  lamda对比影响系数j  eps噪声大小:i
#     if model_my == "XSimGCL":
#         for i in [0.01,0.05,0.1,0.2,0.5,1]:
#             for j in [0,0.01,0.05,0.1,0.2,0.5]:
#                 modify = '-n_layer 2 -l* 1 -lambda {} -eps {} -tau 0.15'.format(j,i)
#                 conf.config[model_my] = modify
#                 rec = SELFRec(conf)
#                 rec.execute()
#                 e = time.time()
#                 print("Running time: %f s" % (e - s))
#     elif model_my == "SimGCL":
#         #SimGCL  lamda对比影响系数j  eps噪声大小:i
#         for i in [0.01,0.05,0.1,0.2,0.5,1]:
#             for j in [0,0.01,0.05,0.1,0.2,0.5]:
#                 modify = '-n_layer 2 -lambda {} -eps {}'.format(j,i)
#                 conf.config[model_my] = modify
#                 rec = SELFRec(conf)
#                 rec.execute()
#                 e = time.time()
#                 print("Running time: %f s" % (e - s))
#     elif model_my == "DirectAU":
#         #gamma为i -n_layers卷积层数
#         for i in [0.2,0.5,1,2,5,10]:
#             for j in [1,2,3]:
#                 modify = '-gamma {} -n_layers {}'.format(i, j)
#                 conf.config[model_my] = modify
#                 rec = SELFRec(conf)
#                 rec.execute()
#                 e = time.time()
#                 print("Running time: %f s" % (e - s))
#     elif model_my == "SGL":
#         #i即 augtype 0:ND随机结点丢失  1:ED随机边丢失 2:RW随机游走
#         #
#         for i in [0]:
#             for j in [0.005,0.01,0.05,0.1,0.5]:
#                 for k in [0.1,0.2,0.5,1.0]:
#                     for l in [0,0.1,0.2,0.3,0.4,0.5]:
#                         modify = '-n_layer 2 -lambda {} -droprate {} -augtype {} -temp {}'.format(j,l,i,k)
#                         conf.config[model_my] = modify
#                         rec = SELFRec(conf)
#                         rec.execute()
#                         e = time.time()
#                         print("Running time: %f s" % (e - s))
#     elif model_my == "BUIR":
#         for i in [0,0.1,0.2,0.3,0.4,0.5]:
#             for j in [1, 2, 3]:
#                 modify = '-n_layer {} -tau 0.995 -drop_rate {}'.format(j, i)
#                 conf.config[model_my] = modify
#                 rec = SELFRec(conf)
#                 rec.execute()
#                 e = time.time()
#                 print("Running time: %f s" % (e - s))
#     elif model_my == "SelfCF":
#         for i in [0.01,0.05,0.1,0.2,0.5]:
#             for j in [1, 2, 3, 4]:
#                 modify = '-n_layer {} -tau {}'.format(j, i)
#                 conf.config[model_my] = modify
#                 rec = SELFRec(conf)
#                 rec.execute()
#                 e = time.time()
#                 print("Running time: %f s" % (e - s))
#     elif model_my == "LightGCN":
#         for i in [1,2,3,4]:
#             modify = '-n_layer {}'.format(i)
#             conf.config[model_my] = modify
#             rec = SELFRec(conf)
#             rec.execute()
#             e = time.time()
#             print("Running time: %f s" % (e - s))
#     elif model_my == "MF":
#         rec = SELFRec(conf)
#         rec.execute()
#         e = time.time()
#         print("Running time: %f s" % (e - s))
"""
    共有参数查找
"""
#for model_my in  ["SGL","BUIR","SelfCF","LightGCN","MF"]:
for model_my in ["DirectAU"]:
    s = time.time()
    conf = ModelConf('./conf/' + model_my + '.conf')
    conf.config['training.set'] = './dataset/'+data_my+'/train.txt'
    conf.config['val.set'] = './dataset/'+data_my+'/val.txt'
    conf.config['test.set'] = './dataset/'+data_my+'/test.txt'
    conf.config['name'] = data_my
    conf.config['model.name'] = model_my
    for i in [0.0002,0.0004,0.0006,0.0008,0.001,0.01]:
        for j in [0.02,0.04,0.06,0.08,0.1,1]:
            conf.config['learnRate']=str(i)
            conf.config['reg.lambda']=str(j)
            if model_my == "XSimGCL":
                modify = '-n_layer 2 -l* 1 -lambda 0.1 -eps 0.2 -tau 0.15'
                conf.config[model_my] = modify
                rec = SELFRec(conf)
                rec.execute()
                e = time.time()
                print("Running time: %f s" % (e - s))
            elif model_my == "SimGCL":
                modify = '-n_layer 2 -lambda 0.2 -eps 1'
                conf.config[model_my] = modify
                rec = SELFRec(conf)
                rec.execute()
                e = time.time()
                print("Running time: %f s" % (e - s))
            elif model_my == "DirectAU":
                modify = '-gamma 0.5 -n_layers 2'
                conf.config[model_my] = modify
                rec = SELFRec(conf)
                rec.execute()
                e = time.time()
                print("Running time: %f s" % (e - s))
            elif model_my == "SGL":
                modify = '-n_layer 2 -lambda 0.05 -droprate 0.3 -augtype 0 -temp 0.1'
                conf.config[model_my] = modify
                rec = SELFRec(conf)
                rec.execute()
                e = time.time()
                print("Running time: %f s" % (e - s))
            elif model_my == "BUIR":
                modify = '-n_layer 1 -tau 0.995 -drop_rate 0.2'
                conf.config[model_my] = modify
                rec = SELFRec(conf)
                rec.execute()
                e = time.time()
                print("Running time: %f s" % (e - s))
            elif model_my == "SelfCF":
                modify = '-n_layer 1 -tau 0.5'
                conf.config[model_my] = modify
                rec = SELFRec(conf)
                rec.execute()
                e = time.time()
                print("Running time: %f s" % (e - s))
            elif model_my == "LightGCN":
                modify = '-n_layer 1'
                conf.config[model_my] = modify
                rec = SELFRec(conf)
                rec.execute()
                e = time.time()
                print("Running time: %f s" % (e - s))
            elif model_my == "MF":
                rec = SELFRec(conf)
                rec.execute()
                e = time.time()
                print("Running time: %f s" % (e - s))
