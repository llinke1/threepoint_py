import numpy as np
import os
from scipy.interpolate import CubicSpline

from .utility import readTableFile, save_splines, load_splines

class cosebis:
    def __init__(self, thMin: float, thMax: float, nMax: int, 
                 folderTs="None", folderWs="None", cosebitype="log",
                 fileTRoots="None", fileTNorms="None"):
        
        self.thMin=thMin
        self.thMax=thMax
        self.nMax=nMax
        self.cosebitype=cosebitype

        if self.nMax>20:
            raise ValueError("I only have the roots and norm for the COSEBI filter functions for n <= 20")
        
        if self.cosebitype!="log":
            raise NotImplementedError("Only log cosebis are implemented. Change cosebitype to 'log'")

        # if not os.path.exists(folderWs):
        #     print(f"Folder {folderWs} does not exist. Will calculate Ws.")
        #     os.mkdir(folderWs)
    
        #     if not os.path.exists(folderTs):
        #         print(f"Folder {folderTs} does not exist. Will calculate Ts.")

        #     self.Ws=self.calculateWs()
        #     self.saveWs(folderWs)

        # else:
        #     print(f"Reading Ws from {folderWs}")
        #     self.Ws = self.readWs(folderWs)


    def readTRootsNorms(self, folderRootsNorms):
        fn_norms=f"{folderRootsNorms}/Normalization_{self.thMin:.2f}-{self.thMax:.2f}.table"

        self.Tnorms=readTableFile(fn_norms)

        fn_roots=f"{folderRootsNorms}/Root_{self.thMin:.2f}-{self.thMax:.2f}.table"

        self.Troots=readTableFile(fn_roots)


    def calculateTs(self, folderRootsNorms, filenameTs="None"):

        self.readTRootsNorms(folderRootsNorms)

        thetas=np.geomspace(self.thMin, self.thMax, 10000, dtype=np.longdouble)
        thetas_rad=np.deg2rad(thetas/60)
        zs=np.log(thetas_rad/np.deg2rad(self.thMin/60))
        self.Ts={}

        for n in range(1, self.nMax):
            roots=self.Troots[n]
            norm=self.Tnorms[n]

            t=norm*np.ones_like(thetas)
            for i in range(0, n+1):
                t*=(zs-roots[i])
            

            self.Ts[n]=CubicSpline(thetas, t)

        if filenameTs!="None":
            self.saveTs(filenameTs)



    def saveTs(self, filenameTs):
        save_splines(self.Ts, filenameTs)

    def loadTs(self, filenameTs):
        self.Ts=load_splines(filenameTs)