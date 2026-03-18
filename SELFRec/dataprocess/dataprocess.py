import numpy as np
"""
    1.修改dataset dataset为处理好未切分的原数据 例a_final.txt
    2.修改save_path save_path为用来保存切分数据的文件夹 最后生成三个文件 train.txt val.txt test.txt
"""
dataset  = "amazon_book_final"
save_path = "amazon_book_min"

class myLoader():
    def __init__(self,data_name ):
        datapath = '../dataprocess/'
        data_file = datapath + '/' + data_name + '.txt'
        self.split = False
        self.n_user = 0
        self.m_item = 0
        self.path = './data/'
        trainUniqueUsers, trainItem, trainUser = [], [], []
        validUniqueUsers, validItem, validUser = [], [], []
        testUniqueUsers, testItem, testUser = [], [], []
        self.trainSize = 0
        self.validSize = 0
        self.testSize = 0
        lines = open(data_file).readlines()
        for line in lines:
            # user一个int item一个列表
            user, items = line.strip().split(' ', 1)
            print(user)
            items = items.split(' ')
            uid = int(user) - 1
            itemids = [int(itemstr) - 1 for itemstr in items]
            trainUniqueUsers.append(uid)
            trainUser.extend([uid] * (len(items) - 2))
            trainItem.extend(itemids[:-2])
            self.n_user = max(self.n_user, uid)
            self.m_item = max(self.m_item, max(itemids))
            self.trainSize += len(items) - 2

            validUniqueUsers.append(uid)
            validUser.extend([uid])
            validItem.extend([itemids[-2]])
            self.validSize += 1

            testUniqueUsers.append(uid)
            testUser.extend([uid])
            testItem.extend([itemids[-1]])
            self.testSize += 1

        self.trainUniqueUsers = np.array(trainUniqueUsers)
        self.trainUser = np.array(trainUser)
        self.trainItem = np.array(trainItem)

        self.m_item += 1
        self.n_user += 1
        self.testUniqueUsers = np.array(testUniqueUsers)
        self.testUser = np.array(testUser)
        self.testItem = np.array(testItem)

        self.validUniqueUsers = np.array(validUniqueUsers)
        self.validUser = np.array(validUser)
        self.validItem = np.array(validItem)

Load = myLoader(dataset)
record = []
for i,j in zip(Load.trainUser,Load.trainItem):
	record.append(str(i) + ' ' + str(j) + ' 1\n')

with open(save_path+'/train.txt', 'w') as file:
	file.writelines(record)
# 关闭文件
file.close()


record = []
for i,j in zip(Load.testUser,Load.testItem):
	record.append(str(i) + ' ' + str(j) + ' 1\n')
with open(save_path+'/test.txt', 'w') as file:
	file.writelines(record)
file.close()

record = []
for i,j in zip(Load.validUser,Load.validItem):
	record.append(str(i) + ' ' + str(j) + ' 1\n')
with open(save_path+'/val.txt', 'w') as file:
	file.writelines(record)
file.close()