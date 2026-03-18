import numpy as np
"""
数据min化 数据切割

    1.修改flag  如果id是从0开始则flag为-1 如果是从1开始则flag=0
    2.修改data_name  原始数据名称例 a.txt 则data_name="a"
    3.处理完的数据为 a_final.txt
"""

flag = -1
data_name = "amazon_book"
#最大用户数
max_user = 3000
#最大商品种类
max_item = 3000
#每个用户最多商品交互次数
item_len = 100

datapath = './'
data_file_origin = datapath + '/' + data_name + '.txt'
path = './data/'
lines = open(data_file_origin).readlines()
record = []
completion={}

length = 0
idx=0
for line in lines:
    length+=1
    # user一个int item一个列表
    user, items = line.strip().split(' ', 1)
    items = items.split(' ')
    uid = int(user)-flag
    #用户数小于5000
    if int(user)==max_user:
        with open(data_name + "_final" + '.txt', 'w') as file:
            file.writelines(record)
        # 关闭文件
        file.close()
        record=[]
    #用户数小于5000 再加4000是为了后续补全缺少的商品
    if int(user)>max_user+10000:
        break
    itemids = [int(itemstr)-flag  for itemstr in items]
    tempids=[]
    for i in itemids:
        #商品编号
        if int(i) <max_item:
            tempids.append(i)
        if len(tempids)>item_len:
            break
    if int(user)>max_user and len(tempids)>=3:
        completion[idx] = tempids
        idx+=1

    temp = str(uid)+" "
    for j in tempids:
        temp = temp + str(j) + " "
    temp +='\n'
    record.append(temp)



data_name_check = data_name+"_final"
datapath = './'
data_file_final = datapath + '/' + data_name_check + '.txt'
path = './data/'
lines_final = open(data_file_final).readlines()
sum=0
#用于记录商品不足的用户id
loos_itemids=[]
idx = 0
record=[]
for line in lines_final:
    # user一个int item一个列表
    try:
        user, items = line.strip().split(' ', 1)
        items = items.split(' ')
        itemids = [int(itemstr) - flag for itemstr in items]
        if (len(itemids) < 3):
            loos_itemids.append(user)
            print(user)
            sum+=1
            items_completion = completion[idx]
            idx+=1
            temp = str(user) + " "
            for j in items_completion:
                temp = temp + str(j) + " "
            temp += '\n'
            record.append(temp)
        else:
            record.append(line)
    except:
        user = line.strip().split(' ',1)

        loos_itemids.append(user)
        print(user)
        user = int(user[0])
        sum+=1
        items_completion = completion[idx]
        idx += 1
        temp = str(user) + " "
        for j in items_completion:
            temp = temp + str(j) + " "
        temp += '\n'
        record.append(temp)

    if int(user)>max_user:
        break
print("缺失数：",sum)

with open(data_name + "_final" + '.txt', 'w') as file:
    file.writelines(record)
# 关闭文件
file.close()

print(idx)

class myloader():
    def __init__(self, name):
        # train or test
        datapath = './'
        data_file = datapath  + name+ "_final" + '.txt'
        self.split = False
        self.n_user = 0
        self.m_item = 0
        self.path = './'
        trainUniqueUsers, trainItem, trainUser = [], [], []
        validUniqueUsers, validItem, validUser = [], [], []
        testUniqueUsers, testItem, testUser = [], [], []
        self.trainSize = 0
        self.validSize = 0
        self.testSize = 0

        lines = open(data_file).readlines()
        for line in lines:
            user, items = line.strip().split(' ', 1)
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

        self.Graph = None
        print(f"#of users: {self.n_user} and #of items: {self.m_items}")
        print(f"{self.trainSize} interactions for training")
        print(f"{self.validSize} interactions for validation")
        print(f"{self.testSize} interactions for testing")
        print(
            f"{name} Sparsity : {(self.trainSize + self.validSize + self.testSize) / self.n_users / self.m_items}")

    @property
    def m_items(self):
        return self.m_item
    @property
    def n_users(self):
        return self.n_user
myloader(data_name)