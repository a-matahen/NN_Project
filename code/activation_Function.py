import numpy as np

def softmaxx(arr):
    #here we used the axis and the keepdims if we have 2D array to keep the same dimntions here you can remove them cuse 1D array used
    #axis=-1 work on max for ech row axis=0 work on the max on for each column

    shifting= arr- np.max(arr,axis=-1,keepdims=True,)
    #we use the shifting for privent the overflow when put the numbers in the exp_
    exp_arr=np.exp(shifting)

    sum_exp=np.sum(exp_arr,axis=-1,keepdims=True )
    prob=exp_arr/sum_exp
    #round_prob=np.round(prob,5)

    print(shifting)
    print(exp_arr)
    print(prob)
    #print(round_prob)
