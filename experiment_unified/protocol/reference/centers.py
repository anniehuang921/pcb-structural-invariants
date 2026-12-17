def centers(t,y):
    phase=(t>=128)!=(y>=128)
    avg=windows(phase,(3,3)).sum((-1,-2))
    grid=avg[11:627,11:627].reshape(56,11,56,11).transpose(0,2,1,3).reshape(-1,121)
    yy,xx=np.divmod(np.arange(121),11);off=(grid*200-(yy-5)**2-(xx-5)**2).argmax(1)
    row,col=np.divmod(np.arange(len(off)),56)
    return np.c_[12+11*col+off%11,12+11*row+off//11],grid.max(1)
