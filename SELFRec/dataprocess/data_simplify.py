data_name = "Beauty_min"
datapath = '../dataprocess/'
data_file = datapath + '/' + data_name + '.txt'
path = './data/'
lines = open(data_file).readlines()
record = []


for line in lines:
    # user一个int item一个列表
    user, items = line.strip().split(' ', 1)
    items = items.split(' ')
    uid = int(user)
    itemids = [int(itemstr) for itemstr in items]
    tempids=[]
    for i in itemids:
        if int(i) <7000:
            tempids.append(i)
        if len(tempids)>10:
            break
    temp = str(uid)+" "
    for j in tempids:
        temp = temp + str(j) + " "
    temp +='\n'
    record.append(temp)

with open(data_name+"_min_simplify"+'.txt', 'w') as file:
	file.writelines(record)
# 关闭文件
file.close()