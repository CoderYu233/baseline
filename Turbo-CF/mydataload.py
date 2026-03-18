import scipy.sparse as sp
from re import split
import numpy as np



class mydataload(object):

    def __init__(self,name):
        self.name = name
        train = "./dataset/"+name+"/train.txt"
        test = "./dataset/" + name + "/test.txt"
        self.user_num = 0
        self.item_num = 0
        self.interaction_tra = self.__create_sparse_interaction_matrix(train,"train")
        self.interaction_tst = self.__create_sparse_interaction_matrix(test,"test")




    def __create_sparse_interaction_matrix(self,file,type):

        data = []
        with open(file) as f:
            for line in f:
                items = split(' ', line.strip())
                user_id = items[0]
                item_id = items[1]
                weight = items[2]
                data.append([user_id, item_id, float(weight)])
                self.user_num = max(self.user_num, int(user_id))
                self.item_num = max(self.item_num, int(item_id))

        # print()

        row, col, entries = [], [], []
        for pair in data:
            row += [int(pair[0])]
            col += [int(pair[1])]
            entries += [1.0]
        interaction_mat = sp.csr_matrix((entries, (row, col)), shape=(self.user_num+1,self.item_num+1),dtype=np.float32)

        norm_adj = interaction_mat.tocsr()
        # 将归一化后的邻接矩阵norm_adj保存为一个.npz文件。.npz文件是一种用于存储多个NumPy数组的文件格式。
        # sp.save_npz("./dataset/"+self.name + '/'+type+'.npz', norm_adj)
        return interaction_mat
