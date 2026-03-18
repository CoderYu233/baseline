import utils
import torch
import numpy as np
import dataloader
import time
from parse import parse_args
import multiprocessing
import os
from os.path import join
from model import LightGCN, PureMF, UltraGCN, SGCN, GTN
from trainers import GraphRecTrainer
from utils import EarlyStopping


def cprint(words : str):
    print(f"\033[0;30;43m{words}\033[0m")

"""
更换数据库时修改parse.py中的data_name

"""
for q in ["sports"]:
        #for j in [0.001, 0.005, 0.01, 0.05, 0.1]:
            os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
            args = parse_args()
            args.data_name = q
            args.model_name="LightGCN"
            args.recdim = 256
            args.layer=3
            # args.lr=0.0008
            # args.decay = 0.04
            args.epochs = 1000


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
            elif args.model_name == 'GTN':
                model = GTN(args, dataset)
            else:
                model = PureMF(args, dataset)
            model = model.to(args.device)
            trainer = GraphRecTrainer(model, dataset, args)

            checkpoint_path = utils.getFileName("./checkpoints/", args)
            print(f"load and save to {checkpoint_path}")

            # if args.do_eval:
            #     pass
            #     # #trainer.load(checkpoint_path)
            #     # trainer.model.load_state_dict(torch.load(checkpoint_path))
            #     # print(f'Load model from {checkpoint_path} for test!')
            #     # #scores, result_info, _ = trainer.test(0, full_sort=True)
            #     # scores, result_info, _ = trainer.complicated_eval()
            #
            # else:
            early_stopping = EarlyStopping(checkpoint_path, patience=10, verbose=True)
            for epoch in range(args.epochs):
                trainer.train(epoch)
                # evaluate on MRR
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
            scores, result_info, _ = trainer.test('best', full_sort=True)
            #scores, result_info, _ = trainer.complicated_eval()
            scores, result_info, _ = trainer.complicated_eval()
            record = []
            record.append(
                "{}_emb:{}_LR:{}_L2:{}_layers:{}_beta:{}_lamda:{}\n".format(args.data_name, args.recdim, args.lr, args.decay, args.layer,args.beta,args.lambda2))
            # record.append("UK:{}_IK:{}_UUK:{}_IIK:{}\n".format(args.distill_userK, args.distill_itemK, args.distill_uuK,
            #                                                    args.distill_iiK))
            record.append(
                "hit10:{:.8f}   ndcg10:{:.8f}   hit20:{:.8f}   ndcg20:{:.8f}\n".format(scores[4], scores[5], scores[8],
                                                                                       scores[9]))
            record.append(
                "hit1:{:.8f}     ndcg1:{:.8f}    recall1:{:.8f}    precision1:{:.8f} \n"
                "hit5:{:.8f}     ndcg5:{:.8f}    recall5:{:.8f}    precision5:{:.8f} \n"
                "hit10:{:.8f}    ndcg10:{:.8f}   recall10:{:.8f}   precision10:{:.8f}\n"
                "hit15:{:.8f}    ndcg15:{:.8f}   recall15:{:.8f}   precision15:{:.8f}\n"
                "hit20:{:.8f}    ndcg20:{:.8f}   recall20:{:.8f}   precision20:{:.8f}\n"
                "hit40:{:.8f}    ndcg40:{:.8f}   recall40:{:.8f}   precision40:{:.8f}\n\n".format(
                    scores[0], scores[1], scores[12], scores[13],
                    scores[2], scores[3], scores[14], scores[15],
                    scores[4], scores[5], scores[16], scores[17],
                    scores[6], scores[7], scores[18], scores[19],
                    scores[8], scores[9], scores[20], scores[21],
                    scores[10], scores[11], scores[22], scores[23]))
            with open('./record' + args.data_name + '_GTN.txt', 'a') as file:
                file.writelines(record)
            file.close()
