import sys
from os.path import abspath
from time import strftime, localtime, time

from data.data import Data
import torch
import Utils.TimeLogger as logger
from Utils.TimeLogger import log
from Params import args
from Model import Model, vgae_encoder, vgae_decoder, vgae, DenoisingNet
from DataHandler import DataHandler, TstData, TrnData
import numpy as np
from Utils.Utils import calcRegLoss, pairPredict
import os
from copy import deepcopy
import scipy.sparse as sp
import random
from numpy.linalg import norm
from math import sqrt, exp
from numba import jit
import heapq
from data.loader import FileIO
from data.ui_graph import Interaction
from util.evaluation import ranking_evaluation
import torch.utils.data as dataloader

class Coach:
	def __init__(self, handler):
		self.handler = handler
		predir = './Datasets/' + args.data + '/'
		trnfile = predir + 'train.txt'
		tstfile = predir + 'test.txt'
		training_data = FileIO.load_data_set(trnfile, 'graph')
		test_data = FileIO.load_data_set(tstfile, 'graph')
		conf = {}
		self.data = Interaction(conf, training_data, test_data)
		self.topN = "1,5,10,15,20,40"

		print('USER', args.user, 'ITEM', args.item)
		print('NUM OF INTERACTIONS', self.handler.trnLoader.dataset.__len__())
		self.metrics = dict()
		mets = ['Loss', 'preLoss', 'Recall', 'NDCG']
		for met in mets:
			self.metrics['Train' + met] = list()
			self.metrics['Test' + met] = list()
		predir = './Datasets/' + args.data + '/'
		trnfile = predir + 'train.txt'
		tstfile = predir + 'test.txt'
		training_data = FileIO.load_data_set(trnfile, 'graph')
		test_data = FileIO.load_data_set(tstfile, 'graph')
		conf = {}
		data = Interaction(conf, training_data, test_data)
		trnMat = sp.coo_matrix(data.interaction_mat)
		tstMat = sp.coo_matrix(data.test_sp)
		#args.user, args.item = trnMat.shape
		#self.torchBiAdj = self.makeTorchAdj(trnMat)
		#trnData = TrnData(trnMat)
		#self.trnLoader = dataloader.DataLoader(trnData, batch_size=args.batch, shuffle=True, num_workers=0)
		tstData = TstData(tstMat, trnMat)
		self.tstLoader = dataloader.DataLoader(tstData, batch_size=args.tstBat, shuffle=False, num_workers=0)
	def makePrint(self, name, ep, reses, save):
		ret = 'Epoch %d/%d, %s: ' % (ep, args.epoch, name)
		for metric in reses:
			val = reses[metric]
			ret += '%s = %.4f, ' % (metric, val)
			tem = name + metric
			if save and tem in self.metrics:
				self.metrics[tem].append(val)
		ret = ret[:-2] + '  '
		return ret

	def run(self):
		self.prepareModel()
		log('Model Prepared')

		recallMax = 0
		ndcgMax = 0
		bestEpoch = 0

		stloc = 0
		log('Model Initialized')

		for ep in range(stloc, args.epoch):
			temperature = max(0.05, args.init_temperature * pow(args.temperature_decay, ep))
			tstFlag = (ep % args.tstEpoch == 0)
			reses = self.trainEpoch(temperature)
			log(self.makePrint('Train', ep, reses, tstFlag))
			if tstFlag:
				reses_val,reses_test = self.testEpoch()
				if (reses_val['Recall20'] > recallMax):
					recallMax = reses_val['Recall20']
					ndcgMax = reses_val['NDCG20']
					best_reses_val = reses_val
					best_reses_test = reses_test
					bestEpoch = ep
				log(self.makePrint('Test', ep, reses_val, tstFlag))
			print()
		#print('Best epoch : ', bestEpoch, ' , Recall : ', recallMax, ' , NDCG : ', ndcgMax)
		log(self.makePrint('Val Best epoch : ', bestEpoch, best_reses_val, tstFlag))
		log(self.makePrint('Test Best epoch : ', bestEpoch, best_reses_test, tstFlag))
		record = []
		record.append(
			"model_name:{}  emb:{}  ib_reg:{} ssl_reg:{} lambda0:{} gamma:{}  lr: {}  l2: {} dataset: {}  \n".format("AdaGCL",
																				  args.latdim,
																				  args.ib_reg,
																				  args.ssl_reg,
																				  args.lambda0,
																				  args.gamma,
																				  args.lr,
																				  args.reg,
																				  args.data))
		record.append(
			"batch:{}  test_batch:{}  seed:{}\n".format(args.batch,args.tstBat,args.seed))
		for i in [1,5,10,15,20,40]:
			strline = "Recall{}: ".format(i)+str(best_reses_test["Recall{}".format(i)]) + "  NDCG{}: ".format(i)+str(best_reses_test["NDCG{}".format(i)]) + "\n"
			record.append(strline)
		record.append("\n")
		with open('record_' + args.data + '_' + 'AdaGCL' + '.txt', 'a') as file:
			file.writelines(record)
		file.close()

	def prepareModel(self):
		self.model = Model().cuda()

		encoder = vgae_encoder().cuda()
		decoder = vgae_decoder().cuda()
		self.generator_1 = vgae(encoder, decoder).cuda()
		self.generator_2 = DenoisingNet(self.model.getGCN(), self.model.getEmbeds()).cuda()
		self.generator_2.set_fea_adj(args.user+args.item, deepcopy(self.handler.torchBiAdj).cuda())

		self.opt = torch.optim.Adam(self.model.parameters(), lr=args.lr, weight_decay=0)
		self.opt_gen_1 = torch.optim.Adam(self.generator_1.parameters(), lr=args.lr, weight_decay=0)
		self.opt_gen_2 = torch.optim.Adam(filter(lambda p: p.requires_grad, self.generator_2.parameters()), lr=args.lr, weight_decay=0, eps=args.eps)

	def trainEpoch(self, temperature):
		trnLoader = self.handler.trnLoader
		trnLoader.dataset.negSampling()
		generate_loss_1, generate_loss_2, bpr_loss, im_loss, ib_loss, reg_loss = 0, 0, 0, 0, 0, 0
		steps = trnLoader.dataset.__len__() // args.batch

		for i, tem in enumerate(trnLoader):
			data = deepcopy(self.handler.torchBiAdj).cuda()

			data1 = self.generator_generate(self.generator_1)

			self.opt.zero_grad()
			self.opt_gen_1.zero_grad()
			self.opt_gen_2.zero_grad()

			ancs, poss, negs = tem
			ancs = ancs.long().cuda()
			poss = poss.long().cuda()
			negs = negs.long().cuda()

			out1 = self.model.forward_graphcl(data1)
			out2 = self.model.forward_graphcl_(self.generator_2)

			loss = self.model.loss_graphcl(out1, out2, ancs, poss).mean() * args.ssl_reg
			im_loss += float(loss)
			loss.backward()

			self.opt.step()
			self.opt.zero_grad()

			# info bottleneck
			_out1 = self.model.forward_graphcl(data1)
			_out2 = self.model.forward_graphcl_(self.generator_2)

			loss_ib = self.model.loss_graphcl(_out1, out1.detach(), ancs, poss) + self.model.loss_graphcl(_out2, out2.detach(), ancs, poss)
			loss= loss_ib.mean() * args.ib_reg
			ib_loss += float(loss)
			loss.backward()

			self.opt.step()
			self.opt.zero_grad()

			# BPR
			usrEmbeds, itmEmbeds = self.model.forward_gcn(data)
			ancEmbeds = usrEmbeds[ancs]
			posEmbeds = itmEmbeds[poss]
			negEmbeds = itmEmbeds[negs]
			scoreDiff = pairPredict(ancEmbeds, posEmbeds, negEmbeds)
			bprLoss = - (scoreDiff).sigmoid().log().sum() / args.batch
			regLoss = calcRegLoss(self.model) * args.reg
			loss = bprLoss + regLoss
			bpr_loss += float(bprLoss)
			reg_loss += float(regLoss)
			loss.backward()

			loss_1 = self.generator_1(deepcopy(self.handler.torchBiAdj).cuda(), ancs, poss, negs)
			loss_2 = self.generator_2(ancs, poss, negs, temperature)

			loss = loss_1 + loss_2
			generate_loss_1 += float(loss_1)
			generate_loss_2 += float(loss_2)
			loss.backward()

			self.opt.step()
			self.opt_gen_1.step()
			self.opt_gen_2.step()

			log('Step %d/%d: gen 1 : %.3f ; gen 2 : %.3f ; bpr : %.3f ; im : %.3f ; ib : %.3f ; reg : %.3f  ' % (
				i, 
				steps,
				generate_loss_1,
				generate_loss_2,
				bpr_loss,
                im_loss,
                ib_loss,
                reg_loss,
				), save=False, oneline=True)

		ret = dict()
		ret['Gen_1 Loss'] = generate_loss_1 / steps
		ret['Gen_2 Loss'] = generate_loss_2 / steps
		ret['BPR Loss'] = bpr_loss / steps
		ret['IM Loss'] = im_loss / steps
		ret['IB Loss'] = ib_loss / steps
		ret['Reg Loss'] = reg_loss / steps

		return ret

	def testEpoch(self):
		tstLoader = self.handler.tstLoader
		epRecall, epNdcg = [0] * 2
		i = 0
		num = tstLoader.dataset.__len__()
		steps = num // args.tstBat
		score_recall_test = [0]*6
		score_ndcg_test = [0]*6
		score_recall_val = [0] * 6
		score_ndcg_val = [0] * 6
		for usr, trnMask in tstLoader:
			i += 1
			usr = usr.long().cuda()
			trnMask = trnMask.cuda()
			usrEmbeds, itmEmbeds = self.model.forward_gcn(self.handler.torchBiAdj)
			self.temp_user_emb, self.temp_item_emb = usrEmbeds, itmEmbeds
			allPreds = torch.mm(usrEmbeds[usr], torch.transpose(itmEmbeds, 1, 0)) * (1 - trnMask) - trnMask * 1e8
			for index,i in enumerate([1,5,10,15,20,40]):
				#_, topLocs = torch.topk(allPreds, args.topk)
				_, topLocs = torch.topk(allPreds, i)
				recall_val, ndcg_val = self.calcRes(topLocs.cpu().numpy(), self.handler.tstLoader.dataset.tstLocs, usr)

				recall_test, ndcg_test = self.calcRes(topLocs.cpu().numpy(), self.tstLoader.dataset.tstLocs, usr)
				# epRecall += recall
				# epNdcg += ndcg
				score_recall_val[index] +=recall_val
				score_ndcg_val[index] +=ndcg_val
				score_recall_test[index] += recall_test
				score_ndcg_test[index] += ndcg_test
				#log('Steps %d/%d: recall = %.2f, ndcg = %.2f          ' % (i, steps, recall, ndcg), save=False, oneline=True)
		ret_val = dict()
		ret_test = dict()
		ret_val['Recall1'] = score_recall_val[0] / num
		ret_val['NDCG1'] = score_ndcg_val[0] / num
		ret_val['Recall5'] = score_recall_val[1] / num
		ret_val['NDCG5'] = score_ndcg_val[1] / num
		ret_val['Recall10'] = score_recall_val[2] / num
		ret_val['NDCG10'] = score_ndcg_val[2] / num
		ret_val['Recall15'] = score_recall_val[3] / num
		ret_val['NDCG15'] = score_ndcg_val[3] / num
		ret_val['Recall20'] = score_recall_val[4] / num
		ret_val['NDCG20'] = score_ndcg_val[4] / num
		ret_val['Recall40'] = score_recall_val[5] / num
		ret_val['NDCG40'] = score_ndcg_val[5] / num

		ret_test['Recall1'] = score_recall_test[0] / num
		ret_test['NDCG1'] = score_ndcg_test[0] / num
		ret_test['Recall5'] = score_recall_test[1] / num
		ret_test['NDCG5'] = score_ndcg_test[1] / num
		ret_test['Recall10'] = score_recall_test[2] / num
		ret_test['NDCG10'] = score_ndcg_test[2] / num
		ret_test['Recall15'] = score_recall_test[3] / num
		ret_test['NDCG15'] = score_ndcg_test[3] / num
		ret_test['Recall20'] = score_recall_test[4] / num
		ret_test['NDCG20'] = score_ndcg_test[4] / num
		ret_test['Recall40'] = score_recall_test[5] / num
		ret_test['NDCG40'] = score_ndcg_test[5] / num
		return ret_val,ret_test



	def calcRes(self, topLocs, tstLocs, batIds):
		assert topLocs.shape[0] == len(batIds)
		allRecall = allNdcg = 0
		for i in range(len(batIds)):
			temTopLocs = list(topLocs[i])
			temTstLocs = tstLocs[batIds[i]]
			tstNum = len(temTstLocs)
			maxDcg = np.sum([np.reciprocal(np.log2(loc + 2)) for loc in range(min(tstNum, args.topk))])
			recall = dcg = 0
			for val in temTstLocs:
				if val in temTopLocs:
					recall += 1
					dcg += np.reciprocal(np.log2(temTopLocs.index(val) + 2))
			recall = recall / tstNum
			ndcg = dcg / maxDcg
			allRecall += recall
			allNdcg += ndcg
		return allRecall, allNdcg

	def generator_generate(self, generator):
		edge_index = []
		edge_index.append([])
		edge_index.append([])
		adj = deepcopy(self.handler.torchBiAdj)
		idxs = adj._indices()

		with torch.no_grad():
			view = generator.generate(self.handler.torchBiAdj, idxs, adj)

		return view

def seed_it(seed):
	random.seed(seed)
	os.environ["PYTHONSEED"] = str(seed)
	np.random.seed(seed)
	torch.cuda.manual_seed(seed)
	torch.cuda.manual_seed_all(seed)
	torch.backends.cudnn.deterministic = True
	torch.backends.cudnn.benchmark = True 
	torch.backends.cudnn.enabled = True
	torch.manual_seed(seed)

if __name__ == '__main__':
	#for q in ["amazon_book_min","yelp2018_min","Office_Products","Beauty"]:
	for q in ["yelp2018"]:
		# for i in [0.1,0.01]:
		# 	for j in [1,0.1,0.01,0.001,0.0001]:
		for j in [1]:
			for k in [4096]:
				for i in [256]:
					if k==4096 and i==2048:
						continue

					for s in  [2021,421]:
						print("batch"+str(k)+"tstBat"+str(i)+"seed"+str(s))
						if k==2048 and i==256 and s==421:
							continue

						# args.ib_reg = i
						args.reg = 0.00001
						args.ssl_reg = j
						args.data = q
						args.batch=k
						args.tstBat=i
						args.seed=s
						with torch.cuda.device(args.gpu):
							logger.saveDefault = True
							seed_it(args.seed)

							log('Start')
							handler = DataHandler()

							handler.myLoadData()
							# handler.LoadData()
							log('Load Data')

							coach = Coach(handler)
							coach.run()
# if __name__ == '__main__':
# 	hyper = {
# 		"amazon_book_min": [0.01, 0.1],
# 		"yelp2018": [0.0001, 0.8],
# 		"Office_Products": [0.0001, 0.1],
# 		"Beauty": [0.1, 0.5],
# 		"Toys_and_Games": [1, 0.8],
# 		"Tools_and_Home_Improvement": [0.01, 0.1],
# 		"gowalla": [0.1, 0.1],
# 		"iFashion": [0.0001, 0.1],
# 		"yelp_origin": [0.01, 1],
# 	}
#
# for q in ["Office_Products"]:
# 	args.data = q
# 	args.latdim = 64
# 	# args.ib_reg = hyper[q][0]
# 	# args.ssl_reg = hyper[q][1]
# 	with torch.cuda.device(args.gpu):
# 		logger.saveDefault = True
# 		seed_it(args.seed)
#
# 		log('Start')
# 		handler = DataHandler()
#
# 		handler.myLoadData()
# 		# handler.LoadData()
# 		log('Load Data')
#
# 		coach = Coach(handler)
# 		coach.run()
