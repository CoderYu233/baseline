import utils
import torch
import numpy as np
import dataloader
import time
from parse import parse_args
import multiprocessing
import os
from os.path import join
from model import LightGCN, PureMF, UltraGCN, SGCN
from trainers import GraphRecTrainer
from utils import EarlyStopping


def cprint(words : str):
    print(f"\033[0;30;43m{words}\033[0m")


os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
args = parse_args()



ROOT_PATH = "./"
CODE_PATH = join(ROOT_PATH, 'code')
DATA_PATH = join(ROOT_PATH, 'data')
BOARD_PATH = join(CODE_PATH, 'runs')
FILE_PATH = join(CODE_PATH, 'checkpoints')
import sys
sys.path.append(join(CODE_PATH, 'sources'))


if not os.path.exists(FILE_PATH):
    os.makedirs(FILE_PATH, exist_ok=True)

args.device = torch.device('cuda' if torch.cuda.is_available() else "cpu")
args.cores = multiprocessing.cpu_count() // 2

utils.set_seed(args.seed)

# let pandas shut up
from warnings import simplefilter
simplefilter(action="ignore", category=FutureWarning)

#目前支持Beauty 和 Office 只需修改model_name
model_name = "Toys_and_Games"

baseline_dict = {"Beauty":[0.0514,0.0264,0.0804,0.0336],
                 "Office":[0.0383,0.0225,0.0561,0.0270],
                 "Toys_and_Games":[0.0549,0.0289,0.0795,0.0347]}
b_score = baseline_dict[model_name]
class GDA():
    def __init__(self,name,args):
        self.name = name
        self.args = args
    def forward(self):
        args = self.args
        args.device = torch.device('cuda' if torch.cuda.is_available() else "cpu")
        args.cores = multiprocessing.cpu_count() // 2
        #Recmodel = register.MODELS[world.model_name](world.config, dataset)
        dataset = dataloader.Loader(args)
        if args.model_name == 'LightGCN':
            model = LightGCN(args, dataset)
        elif args.model_name == 'UltraGCN':
            constraint_mat = dataset.getConstraintMat()
            ii_neighbor_mat, ii_constraint_mat = dataset.get_ii_constraint_mat()
            model = UltraGCN(args, dataset, constraint_mat, ii_constraint_mat, ii_neighbor_mat)
        elif args.model_name == 'SGCN':
            model = SGCN(args, dataset)
        else:
            model = PureMF(args, dataset)
        model = model.to(args.device)
        trainer = GraphRecTrainer(model, dataset, args)
        checkpoint_path = utils.getFileName("./checkpoints/", args)
        print(f"load and save to {checkpoint_path}")

        if args.do_eval:
            pass
            # if args.data_name == 'Office_Products':
            #     checkpoint_path = './checkpoints/Office_Products-LightGCN-Office_Products-4-0.001-0.0001-1000-1-0.7.pth.tar'
            # print(f'Load model from {checkpoint_path} for test!')
            # trainer.load(checkpoint_path)
            #
            # [[distill_user_row, distill_item_col, distill_value], [distill_uu_row, distill_uu_col, distill_uu_value], [distill_ii_row, distill_ii_col, distill_ii_value]] = trainer.generateKorderGraph_UUII(userK=args.distill_userK, itemK=args.distill_itemK, uuK=args.distill_uuK, iiK=args.distill_iiK, threshold=args.distill_thres, uuii_thres=args.uuii_thres)
            # dataset.reset_graph_uuii([[distill_user_row, distill_item_col, distill_value], [distill_uu_row, distill_uu_col, distill_uu_value], [distill_ii_row, distill_ii_col, distill_ii_value]])
            # model.dataset = dataset
            # trainer.dataset = dataset
            # checkpoint_path = utils.getDistillUUIIFileName("./checkpoints_distill/", args)
            # trainer.model.load_state_dict(torch.load(checkpoint_path))
            # model.n_layers = args.distill_layers
            # model.dataset = dataset
            # model.reset_graph()
            # print(f'Load model from {checkpoint_path} for test!')
            # #scores, result_info, _ = trainer.test(0, full_sort=True)
            # scores, result_info, _ = trainer.complicated_eval()

        else:
            checkpoint_path = './checkpoints/sports-LightGCN-sports-3-0.001-0.0001-1000-0-1.0.pth.tar'
            print(f'Load model from {checkpoint_path} for test!')
            trainer.load(checkpoint_path)

            [[distill_user_row, distill_item_col, distill_value], [distill_uu_row, distill_uu_col, distill_uu_value], [distill_ii_row, distill_ii_col, distill_ii_value]] = trainer.generateKorderGraph_UUII(userK=args.distill_userK, itemK=args.distill_itemK, uuK=args.distill_uuK, iiK=args.distill_iiK, threshold=args.distill_thres, uuii_thres=args.uuii_thres)
            dataset.reset_graph_uuii([[distill_user_row, distill_item_col, distill_value], [distill_uu_row, distill_uu_col, distill_uu_value], [distill_ii_row, distill_ii_col, distill_ii_value]])
            model.dataset = dataset
            model.reset_all_uuii()
            model.n_layers = args.distill_layers
            trainer.optim = torch.optim.Adam(model.parameters(), lr=0.001)
            trainer.dataset = dataset
            checkpoint_path = utils.getDistillUUIIFileName("./checkpoints_distill/", args)
            early_stopping = EarlyStopping(checkpoint_path, patience=10, verbose=True)
            for epoch in range(args.epochs):
                trainer.train(epoch)
                if (epoch+1) %10==0:
                    scores, _, _ = trainer.valid(epoch, full_sort=True)
                    early_stopping(np.array(scores[-1:]), trainer.model)
                    if early_stopping.early_stop:
                        print("Early stopping")
                        break
            print('---------------Change to Final testing!-------------------')
            # load the best model
            trainer.model.load_state_dict(torch.load(checkpoint_path))
            valid_scores, _, _ = trainer.valid('best', full_sort=True)
            #trainer.args.train_matrix = test_rating_matrix
            scores, result_info, _ = trainer.complicated_eval()
            record = []
            record.append("{}_emb:{}_LR:{}_L2:{}_layers:{}\n".format(args.data_name, args.recdim, args.lr, args.decay,args.layer))
            record.append("UK:{}_IK:{}_UUK:{}_IIK:{}\n".format(args.distill_userK, args.distill_itemK, args.distill_uuK,
                                                               args.distill_iiK))
            record.append("hit10:{:.8f}   ndcg10:{:.8f}   hit20:{:.8f}   ndcg20:{:.8f}\n".format(scores[4],scores[5],scores[8],scores[9]))
            record.append("hit10:{:.8f}   ndcg10:{:.8f}   hit20:{:.8f}   ndcg20:{:.8f}   total:{:.8f}\n".format((scores[4]-b_score[0])/b_score[0]*100, (scores[5]-b_score[1])/b_score[1]*100, (scores[8]-b_score[2])/b_score[2]*100,
                                                                                       (scores[9]-b_score[3])/b_score[3]*100,(scores[4]-b_score[0])/b_score[0]*100+(scores[5]-b_score[1])/b_score[1]*100+(scores[8]-b_score[2])/b_score[2]*100+
                                                                                       (scores[9]-b_score[3])/b_score[3]*100))
            record.append(
                "hit1:{:.8f}     ndcg1:{:.8f}    recall1:{:.8f}    precision1:{:.8f} \n"
                "hit5:{:.8f}     ndcg5:{:.8f}    recall5:{:.8f}    precision5:{:.8f} \n"
                "hit10:{:.8f}    ndcg10:{:.8f}   recall10:{:.8f}   precision10:{:.8f}\n"
                "hit15:{:.8f}    ndcg15:{:.8f}   recall15:{:.8f}   precision15:{:.8f}\n"
                "hit20:{:.8f}    ndcg20:{:.8f}   recall20:{:.8f}   precision20:{:.8f}\n"
                "hit40:{:.8f}    ndcg40:{:.8f}   recall40:{:.8f}   precision40:{:.8f}\n\n".format(
                    scores[0], scores[1],scores[12],scores[13],
                    scores[2], scores[3],scores[14],scores[15],
                    scores[4],scores[5],scores[16],scores[17],
                    scores[6],  scores[7],scores[18],scores[19],
                    scores[8], scores[9],scores[20],scores[21],
                    scores[10], scores[11], scores[22],scores[23]))
            with open('./record'+self.name+'.txt', 'a') as file:
                file.writelines(record)
            file.close()

# args = parse_args()
# args.data_name = "yelp2018"
# args.model_name="LightGCN"
# args.recdim = 256
# args.distill_userK = 7
# args.distill_itemK=7
# args.distill_uuK=0
# args.distill_iiK=0
# for i in [0.0002, 0.0004, 0.0006, 0.0008, 0.001, 0.01]:
#     for j in [0.02, 0.04, 0.06, 0.08, 0.1, 1]:
#         args.lr = i
#         args.decay = j
#         myModel = GDA("_"+model_name+"_l2",args)
#         myModel.forward()
import time
s=time.time()
args = parse_args()
args.data_name = "sports"
args.model_name="LightGCN"
args.recdim = 256
# for i in [0,3,5,7,9]:
#     for j in [0,3,5,7]:
#             args.distill_userK = i
#             args.distill_itemK = i
#             args.distill_uuK=j
#             args.distill_iiK=j
#             myModel = GDA("_"+model_name+"_uuii",args)
#             myModel.forward()

args.distill_userK = 5
args.distill_itemK = 5
args.distill_uuK = 0
args.distill_iiK = 0
myModel = GDA("_" + model_name + "_uuii", args)
myModel.forward()
e=time.time()
print("Running time: %f s" % (e - s))


# args.distill_uuK=0
# args.distill_iiK=0
# import time
# s=time.time()
#
# myModel = GDA("_"+model_name+"_uuii",args)
# myModel.forward()
# e=time.time()
# print("Running time: %f s" % (e-s))
