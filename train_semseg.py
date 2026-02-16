import argparse
import os
from data_utils.SceneNNDataset import SceneNNDataset
import torch
import datetime
import logging
from pathlib import Path
import sys
import importlib
import shutil
from tqdm import tqdm
import provider
import numpy as np
import time

BASE_DIR=os.path.dirname(os.path.abspath(__file__))
ROOT_DIR=BASE_DIR
sys.path.append(os.path.join(ROOT_DIR,'models'))

NYU40_NAMES=[
    "unknown","wall","floor","cabinet","bed","chair","sofa","table","door","window",
    "bookshelf","picture","counter","blinds","desk","shelves","curtain","dresser","pillow","mirror",
    "floor mat","clothes","ceiling","books","fridge","television","paper","towel","shower curtain","box",
    "whiteboard","person","night stand","toilet","sink","lamp","bathtub","bag","structure","furniture","prop"
]
seg_label_to_cat={i:n for i,n in enumerate(NYU40_NAMES)}

def inplace_relu(m):
    classname=m.__class__.__name__
    if classname.find('ReLU')!=-1:
        m.inplace=True

def parse_args():
    parser=argparse.ArgumentParser('Model')
    parser.add_argument('--model',type=str,default='pointnet_sem_seg',help='model name [default: pointnet_sem_seg]')
    parser.add_argument('--batch_size',type=int,default=16,help='Batch Size during training [default: 16]')
    parser.add_argument('--epoch',default=32,type=int,help='Epoch to run [default: 32]')
    parser.add_argument('--learning_rate',default=0.001,type=float,help='Initial learning rate [default: 0.001]')
    parser.add_argument('--gpu',type=str,default='0',help='GPU to use [default: GPU 0]')
    parser.add_argument('--optimizer',type=str,default='Adam',help='Adam or SGD [default: Adam]')
    parser.add_argument('--log_dir',type=str,default=None,help='Log path [default: None]')
    parser.add_argument('--decay_rate',type=float,default=1e-4,help='weight decay [default: 1e-4]')
    parser.add_argument('--npoint',type=int,default=4096,help='Point Number [default: 4096]')
    parser.add_argument('--step_size',type=int,default=10,help='Decay step for lr decay [default: every 10 epochs]')
    parser.add_argument('--lr_decay',type=float,default=0.7,help='Decay rate for lr decay [default: 0.7]')
    parser.add_argument('--test_area',type=int,default=5,help='Which area to use for test, option: 1-6 [default: 5]')
    return parser.parse_args()

def main(args):
    def log_string(msg):
        logger.info(msg)
        print(msg)

    os.environ["CUDA_VISIBLE_DEVICES"]=args.gpu

    timestr=str(datetime.datetime.now().strftime('%Y-%m-%d_%H-%M'))
    experiment_dir=Path('./log/')
    experiment_dir.mkdir(exist_ok=True)
    experiment_dir=experiment_dir.joinpath('sem_seg')
    experiment_dir.mkdir(exist_ok=True)
    if args.log_dir is None:
        experiment_dir=experiment_dir.joinpath(timestr)
    else:
        experiment_dir=experiment_dir.joinpath(args.log_dir)
    experiment_dir.mkdir(exist_ok=True)
    checkpoints_dir=experiment_dir.joinpath('checkpoints/')
    checkpoints_dir.mkdir(exist_ok=True)
    log_dir=experiment_dir.joinpath('logs/')
    log_dir.mkdir(exist_ok=True)

    logger=logging.getLogger("Model")
    logger.setLevel(logging.INFO)
    formatter=logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler=logging.FileHandler('%s/%s.txt'%(log_dir,args.model))
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    log_string('PARAMETER ...')
    log_string(args)

    root="Path to: scenenn_seg_76_raw/scenenn_dec24_data"

    NUM_CLASSES=41
    NUM_POINT=args.npoint
    BATCH_SIZE=args.batch_size

    all_scene_ids=sorted([d for d in os.listdir(root) if os.path.isdir(os.path.join(root,d)) and d.isdigit()])
    train_scene_ids=all_scene_ids[:8]
    test_scene_ids=all_scene_ids[8:12]

    print("start loading training data ...")
    TRAIN_DATASET=SceneNNDataset(root=root,scene_ids=train_scene_ids,num_points=NUM_POINT,block_size=2.0,stride=1.0,min_points_in_block=512)

    print("start loading test data ...")
    TEST_DATASET=SceneNNDataset(root=root,scene_ids=test_scene_ids,num_points=NUM_POINT,block_size=2.0,stride=1.0,min_points_in_block=512)

    trainDataLoader=torch.utils.data.DataLoader(TRAIN_DATASET,batch_size=BATCH_SIZE,shuffle=True,num_workers=10,pin_memory=True,drop_last=True,worker_init_fn=lambda x: np.random.seed(x+int(time.time())))
    testDataLoader=torch.utils.data.DataLoader(TEST_DATASET,batch_size=BATCH_SIZE,shuffle=False,num_workers=10,pin_memory=True,drop_last=False)
    weights=torch.Tensor(TRAIN_DATASET.labelweights).cuda()

    log_string("The number of training data is: %d"%len(TRAIN_DATASET))
    log_string("The number of test data is: %d"%len(TEST_DATASET))

    MODEL=importlib.import_module(args.model)
    shutil.copy('models/%s.py'%args.model,str(experiment_dir))
    shutil.copy('models/pointnet2_utils.py',str(experiment_dir))

    classifier=MODEL.get_model(NUM_CLASSES).cuda()
    criterion=MODEL.get_loss().cuda()
    classifier.apply(inplace_relu)

    def weights_init(m):
        classname=m.__class__.__name__
        if classname.find('Conv2d')!=-1:
            torch.nn.init.xavier_normal_(m.weight.data)
            torch.nn.init.constant_(m.bias.data,0.0)
        elif classname.find('Linear')!=-1:
            torch.nn.init.xavier_normal_(m.weight.data)
            torch.nn.init.constant_(m.bias.data,0.0)

    try:
        ckpt_path=str(experiment_dir)+'/checkpoints/best_model.pth'
        checkpoint=torch.load(ckpt_path)
        start_epoch=checkpoint.get('epoch',0)

        pretrained=checkpoint['model_state_dict']
        model_dict=classifier.state_dict()

        filtered={k:v for k,v in pretrained.items() if k in model_dict and v.shape==model_dict[k].shape}

        missing=[k for k in model_dict.keys() if k not in filtered]
        skipped=[k for k in pretrained.keys() if (k not in model_dict or (k in model_dict and pretrained[k].shape!=model_dict[k].shape))]

        classifier.load_state_dict(filtered,strict=False)

        log_string(f'Loaded pretrained weights from {ckpt_path}')
        print(f'Loaded pretrained weights from {ckpt_path}')
        log_string(f'Skipped {len(skipped)} keys (mismatch or not found). Example: {skipped[:5]}')
        log_string(f'Missing {len(missing)} keys in checkpoint. Example: {missing[:5]}')
        print(f'Skipped {len(skipped)} keys (mismatch or not found). Example: {skipped[:5]}',f'Missing {len(missing)} keys in checkpoint. Example: {missing[:5]}')

    except Exception as e:
        log_string(f'No compatible pretrained model found, training from scratch. Reason: {e}')
        print(f'No compatible pretrained model found, training from scratch. Reason: {e}')
        start_epoch=0
        classifier=classifier.apply(weights_init)

    if args.optimizer=='Adam':
        optimizer=torch.optim.Adam(classifier.parameters(),lr=args.learning_rate,betas=(0.9,0.999),eps=1e-08,weight_decay=args.decay_rate)
    else:
        optimizer=torch.optim.SGD(classifier.parameters(),lr=args.learning_rate,momentum=0.9)

    def bn_momentum_adjust(m,momentum):
        if isinstance(m,torch.nn.BatchNorm2d) or isinstance(m,torch.nn.BatchNorm1d):
            m.momentum=momentum

    LEARNING_RATE_CLIP=1e-5
    MOMENTUM_ORIGINAL=0.1
    MOMENTUM_DECCAY=0.5
    MOMENTUM_DECCAY_STEP=args.step_size

    global_epoch=0
    best_iou=0

    for epoch in range(start_epoch,args.epoch):
        log_string('**** Epoch %d (%d/%s) ****'%(global_epoch+1,epoch+1,args.epoch))
        lr=max(args.learning_rate*(args.lr_decay**(epoch//args.step_size)),LEARNING_RATE_CLIP)
        log_string('Learning rate:%f'%lr)
        for param_group in optimizer.param_groups:
            param_group['lr']=lr
        momentum=MOMENTUM_ORIGINAL*(MOMENTUM_DECCAY**(epoch//MOMENTUM_DECCAY_STEP))
        if momentum<0.01:
            momentum=0.01
        print('BN momentum updated to: %f'%momentum)
        classifier=classifier.apply(lambda x: bn_momentum_adjust(x,momentum))
        num_batches=len(trainDataLoader)
        total_correct=0
        total_seen=0
        loss_sum=0
        classifier=classifier.train()

        for i,(points,target) in tqdm(enumerate(trainDataLoader),total=len(trainDataLoader),smoothing=0.9):
            optimizer.zero_grad()

            points=points.data.numpy()
            points=torch.Tensor(points)
            points,target=points.float().cuda(),target.long().cuda()
            points=points.transpose(2,1)

            seg_pred,trans_feat=classifier(points)
            seg_pred=seg_pred.contiguous().view(-1,NUM_CLASSES)

            batch_label=target.view(-1,1)[:,0].cpu().data.numpy()
            target=target.view(-1,1)[:,0]
            loss=criterion(seg_pred,target,trans_feat,weights)
            loss.backward()
            optimizer.step()

            pred_choice=seg_pred.cpu().data.max(1)[1].numpy()
            correct=np.sum(pred_choice==batch_label)
            total_correct+=correct
            total_seen+=points.size(0)*NUM_POINT
            loss_sum+=loss
        log_string('Training mean loss: %f'%(loss_sum/num_batches))
        log_string('Training accuracy: %f'%(total_correct/float(total_seen)))

        if epoch%5==0:
            logger.info('Save model...')
            savepath=str(checkpoints_dir)+'/model.pth'
            log_string('Saving at %s'%savepath)
            state={'epoch':epoch,'model_state_dict':classifier.state_dict(),'optimizer_state_dict':optimizer.state_dict()}
            torch.save(state,savepath)
            log_string('Saving model....')

        with torch.no_grad():
            num_batches=len(testDataLoader)
            total_correct=0
            total_seen=0
            loss_sum=0
            labelweights=np.zeros(NUM_CLASSES)
            total_seen_class=[0 for _ in range(NUM_CLASSES)]
            total_correct_class=[0 for _ in range(NUM_CLASSES)]
            total_iou_deno_class=[0 for _ in range(NUM_CLASSES)]
            classifier=classifier.eval()

            log_string('---- EPOCH %03d EVALUATION ----'%(global_epoch+1))
            for i,(points,target) in tqdm(enumerate(testDataLoader),total=len(testDataLoader),smoothing=0.9):
                points=points.data.numpy()
                points=torch.Tensor(points)
                points,target=points.float().cuda(),target.long().cuda()
                points=points.transpose(2,1)

                seg_pred,trans_feat=classifier(points)
                pred_val=seg_pred.contiguous().cpu().data.numpy()
                seg_pred=seg_pred.contiguous().view(-1,NUM_CLASSES)

                batch_label=target.cpu().data.numpy()
                target=target.view(-1,1)[:,0]
                loss=criterion(seg_pred,target,trans_feat,weights)
                loss_sum+=loss
                pred_val=np.argmax(pred_val,2)
                correct=np.sum((pred_val==batch_label))
                total_correct+=correct
                total_seen+=points.size(0)*NUM_POINT
                tmp,_=np.histogram(batch_label,range(NUM_CLASSES+1))
                labelweights+=tmp

                for l in range(NUM_CLASSES):
                    total_seen_class[l]+=np.sum((batch_label==l))
                    total_correct_class[l]+=np.sum((pred_val==l)&(batch_label==l))
                    total_iou_deno_class[l]+=np.sum(((pred_val==l)|(batch_label==l)))

            labelweights=labelweights.astype(np.float32)/np.sum(labelweights.astype(np.float32))
            mIoU=np.mean(np.array(total_correct_class)/((np.array(total_iou_deno_class,dtype=float))+1e-6))
            log_string('eval mean loss: %f'%(loss_sum/float(num_batches)))
            log_string('eval point avg class IoU: %f'%(mIoU))
            log_string('eval point accuracy: %f'%(total_correct/float(total_seen)))
            log_string('eval point avg class acc: %f'%(np.mean(np.array(total_correct_class)/(np.array(total_seen_class,dtype=float)+1e-6))))

            iou_per_class_str='------- IoU --------\n'
            for l in range(NUM_CLASSES):
                name=seg_label_to_cat.get(l,str(l))
                iou=total_correct_class[l]/float(total_iou_deno_class[l]+1e-6)
                iou_per_class_str+=f"class {l:02d} {name:15s} weight: {labelweights[l]:.3f}, IoU: {iou:.3f}\n"

            log_string(iou_per_class_str)
            log_string('Eval mean loss: %f'%(loss_sum/num_batches))
            log_string('Eval accuracy: %f'%(total_correct/float(total_seen)))

            if mIoU>=best_iou:
                best_iou=mIoU
                logger.info('Save model...')
                savepath=str(checkpoints_dir)+'/best_model.pth'
                log_string('Saving at %s'%savepath)
                state={'epoch':epoch,'class_avg_iou':mIoU,'model_state_dict':classifier.state_dict(),'optimizer_state_dict':optimizer.state_dict()}
                torch.save(state,savepath)
                log_string('Saving model....')
            log_string('Best mIoU: %f'%best_iou)
        global_epoch+=1

if __name__=='__main__':
    args=parse_args()
    main(args)
