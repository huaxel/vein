// LLVM 22 C++ GPU kernel retargetter for blood_gpu/build.sh.
//
// Parses Blood-emitted IR with llvm::parseIRFile, extracts the reachable kernel
// closure, strips host attributes/site metadata, moves AMDGPU allocas to
// private address space, runs the inlining/cleanup pass pipeline in-process,
// and assembles the final module with the checked-in shim templates.
#include "llvm/Analysis/CGSCCPassManager.h"
#include "llvm/Analysis/LoopAnalysisManager.h"
#include "llvm/AsmParser/Parser.h"
#include "llvm/IR/Attributes.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/GlobalAlias.h"
#include "llvm/IR/GlobalIFunc.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PassManager.h"
#include "llvm/IR/Verifier.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/Linker/Linker.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace llvm;

namespace {

const char* kDataLayout =
    "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G10";
const char* kGpuPrefix = "__vein_gpu_";
const char* kTrapSyms[] = {"__blood_trap_"};

[[noreturn]] void fail(const std::string& msg) {
  std::cerr << "retarget_llvm: " << msg << "\n";
  std::exit(1);
}

std::string readFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) fail("cannot read " + path);
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

void writeFile(const std::string& path, const std::string& text) {
  std::ofstream out(path, std::ios::binary);
  if (!out) fail("cannot write " + path);
  out << text;
  if (!out) fail("failed writing " + path);
}

std::string replaceAll(std::string s, const std::string& from, const std::string& to) {
  if (from.empty()) return s;
  size_t pos = 0;
  while ((pos = s.find(from, pos)) != std::string::npos) {
    s.replace(pos, from.size(), to);
    pos += to.size();
  }
  return s;
}

std::string rstripNewlines(std::string s) {
  while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
  return s;
}

bool startsWith(const std::string& s, const std::string& p) {
  return s.size() >= p.size() && s.compare(0, p.size(), p) == 0;
}

bool containsAnyTrap(const std::string& s) {
  for (const char* t : kTrapSyms) {
    if (s.find(t) != std::string::npos) return true;
  }
  return false;
}

std::unique_ptr<Module> parseFile(const std::string& path, LLVMContext& C) {
  SMDiagnostic Err;
  auto M = parseIRFile(path, Err, C);
  if (!M) {
    std::string msg;
    raw_string_ostream os(msg);
    Err.print("retarget_llvm", os);
    fail("cannot parse " + path + ":\n" + os.str());
  }
  return M;
}

std::unique_ptr<Module> parseString(const std::string& text, LLVMContext& C,
                                    const std::string& what) {
  SMDiagnostic Err;
  auto M = parseAssemblyString(text, Err, C);
  if (!M) {
    std::string msg;
    raw_string_ostream os(msg);
    Err.print("retarget_llvm", os);
    fail("cannot parse " + what + ":\n" + os.str());
  }
  return M;
}

struct Abi {
  unsigned buffers = 0;
  std::vector<std::string> scalars;  // "i32" or "f32"
};

Abi deriveAbi(const Function& F, const std::string& shortName) {
  Type* ret = F.getReturnType();
  if (!ret->isIntegerTy(8) && !ret->isVoidTy()) {
    fail("kernel " + shortName + ": unsupported return type");
  }
  Abi abi;
  bool seenScalar = false;
  for (unsigned i = 0; i < F.arg_size(); ++i) {
    Type* ty = F.getFunctionType()->getParamType(i);
    if (ty->isIntegerTy(64)) {
      if (seenScalar) {
        fail("kernel " + shortName + ": buffer (i64) parameter cannot follow scalar parameters");
      }
      ++abi.buffers;
    } else if (ty->isIntegerTy(32)) {
      seenScalar = true;
      abi.scalars.push_back("i32");
    } else if (ty->isFloatTy()) {
      seenScalar = true;
      abi.scalars.push_back("f32");
    } else {
      std::string tyName;
      raw_string_ostream os(tyName);
      ty->print(os);
      fail("kernel " + shortName + ": unsupported parameter type " + os.str());
    }
  }
  if (abi.buffers == 0) {
    fail("kernel " + shortName + ": expected at least one buffer (i64) parameter");
  }
  return abi;
}

std::vector<std::string> callsInFunction(const Function& F) {
  std::vector<std::string> out;
  for (const BasicBlock& BB : F) {
    for (const Instruction& I : BB) {
      const auto* CB = dyn_cast<CallBase>(&I);
      if (!CB) continue;
      const Function* callee = CB->getCalledFunction();
      if (!callee) {
        Value* op = CB->getCalledOperand();
        if (op) op = op->stripPointerCasts();
        callee = dyn_cast<Function>(op);
      }
      if (!callee) continue;
      out.push_back(callee->getName().str());
    }
  }
  return out;
}

struct Closure {
  std::vector<std::string> order;
  std::unordered_set<std::string> defs;
  std::vector<std::string> extOrder;
  std::unordered_set<std::string> ext;
};

Closure computeClosure(Module& M, const std::string& root) {
  Closure cl;
  std::vector<std::string> todo{root};
  while (!todo.empty()) {
    std::string name = todo.back();
    todo.pop_back();
    if (cl.defs.count(name)) continue;
    Function* F = M.getFunction(name);
    if (!F) fail("no function " + name + " in input");
    if (F->isDeclaration()) continue;
    cl.defs.insert(name);
    cl.order.push_back(name);
    for (const std::string& callee : callsInFunction(*F)) {
      bool special = startsWith(callee, "llvm.") || startsWith(callee, kGpuPrefix) ||
                     containsAnyTrap(callee);
      if (special) {
        Function* G = M.getFunction(callee);
        if (G && G->isDeclaration() && !cl.ext.count(callee)) {
          cl.ext.insert(callee);
          cl.extOrder.push_back(callee);
        }
        continue;
      }
      Function* G = M.getFunction(callee);
      if (!G) fail("kernel references unresolved symbol " + callee);
      if (G->isDeclaration()) {
        fail("kernel reaches host symbol " + callee + ": not allowed in device code");
      }
      if (!cl.defs.count(callee)) todo.push_back(callee);
    }
  }
  return cl;
}

void eraseMetadata(Module& M) {
  while (!M.named_metadata_empty()) {
    NamedMDNode* NMD = &*M.named_metadata_begin();
    M.eraseNamedMetadata(NMD);
  }
  for (Function& F : M) {
    F.clearMetadata();
    for (BasicBlock& BB : F) {
      for (Instruction& I : BB) {
        I.eraseMetadataIf([](unsigned, MDNode*) { return true; });
      }
    }
  }
}

void stripProfAndSite(Module& M) {
  for (Function& F : M) {
    for (BasicBlock& BB : F) {
      for (Instruction& I : BB) {
        I.eraseMetadataIf([](unsigned Kind, MDNode*) {
          return Kind == LLVMContext::MD_prof;
        });
        for (unsigned i = 0; i < I.getNumOperands(); ++i) {
          Value* op = I.getOperand(i);
          if (auto* GV = dyn_cast<GlobalValue>(op)) {
            if (startsWith(GV->getName().str(), ".site_")) {
              I.setOperand(i, Constant::getNullValue(op->getType()));
            }
          }
        }
      }
    }
  }
}

void stripHostAttrs(Function& F) {
  static const char* kHostAttrs[] = {
      "target-cpu", "target-features", "probe-stack",
      "stack-probe-size", "tune-cpu", "frame-pointer"};
  for (const char* a : kHostAttrs) F.removeFnAttr(a);
}

void adjustInlining(Function& F, bool isRoot) {
  if (isRoot) {
    // Root is made externally visible before inlining and loses inline hints.
    F.removeFnAttr(Attribute::InlineHint);
    F.removeFnAttr(Attribute::AlwaysInline);
    return;
  }
  if (F.hasFnAttribute(Attribute::InlineHint)) {
    F.removeFnAttr(Attribute::InlineHint);
    F.addFnAttr(Attribute::AlwaysInline);
  }
}

void moveAllocasPrivate(Function& F) {
  std::vector<AllocaInst*> allocas;
  for (BasicBlock& BB : F) {
    for (Instruction& I : BB) {
      if (auto* AI = dyn_cast<AllocaInst>(&I)) allocas.push_back(AI);
    }
  }
  for (AllocaInst* AI : allocas) {
    std::string oldName = AI->getName().str();
    AI->setName(oldName + ".old");
    IRBuilder<> B(AI);
    AllocaInst* p = B.CreateAlloca(AI->getAllocatedType(), 5, AI->getArraySize(),
                                   oldName + ".p");
    p->setAlignment(AI->getAlign());
    IRBuilder<> B2(AI);
    auto* castV = llvm::cast<AddrSpaceCastInst>(B2.CreateAddrSpaceCast(p, AI->getType(), oldName));
    AI->replaceAllUsesWith(castV);
    AI->eraseFromParent();
  }
}

void runPassPipeline(Module& M) {
  static bool targetsInit = false;
  if (!targetsInit) {
    InitializeAllTargets();
    InitializeAllTargetMCs();
    targetsInit = true;
  }
  std::string targetErr;
  const Target* target = TargetRegistry::lookupTarget(M.getTargetTriple(), targetErr);
  std::unique_ptr<TargetMachine> tm;
  if (target) {
    TargetOptions opts;
    tm.reset(target->createTargetMachine(M.getTargetTriple(), "", "", opts, std::nullopt));
  }
  LoopAnalysisManager LAM;
  FunctionAnalysisManager FAM;
  CGSCCAnalysisManager CGAM;
  ModuleAnalysisManager MAM;
  PassBuilder PB(tm.get());
  PB.registerModuleAnalyses(MAM);
  PB.registerCGSCCAnalyses(CGAM);
  PB.registerFunctionAnalyses(FAM);
  PB.registerLoopAnalyses(LAM);
  PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);
  ModulePassManager MPM;
  const char* pipeline =
      "always-inline,function(sroa,instcombine<no-verify-fixpoint>,simplifycfg)";
  if (Error E = PB.parsePassPipeline(MPM, pipeline)) {
    fail("cannot parse pass pipeline: " + toString(std::move(E)));
  }
  MPM.run(M, MAM);
}

std::string moduleToString(Module& M);

struct Prepared {
  std::unique_ptr<Module> M;
  std::string root;
  Abi abi;
  unsigned threads = 0;
  bool rootWasInternal = false;
  std::vector<std::string> bodyOrder;
  std::vector<std::string> extOrder;
};

void reorderFunctions(Module& M, const std::vector<std::string>& order) {
  for (auto it = order.rbegin(); it != order.rend(); ++it) {
    Function* F = M.getFunction(*it);
    if (!F) continue;
    M.getFunctionList().splice(M.getFunctionList().begin(), M.getFunctionList(), F);
  }
}

Prepared prepareKernel(Module& Src, const std::string& shortName,
                       const std::string& triple, const std::string& datalayout,
                       bool amdgcn) {
  std::string prefix = "blood$kern_kern." + shortName + "$";
  std::vector<std::string> roots;
  for (Function& F : Src) {
    std::string name = F.getName().str();
    if (startsWith(name, prefix) && !F.isDeclaration()) {
      std::string suffix = name.substr(prefix.size());
      bool ok = !suffix.empty();
      for (char c : suffix) {
        if (!std::isxdigit(static_cast<unsigned char>(c))) {
          ok = false;
          break;
        }
      }
      if (ok) roots.push_back(name);
    }
  }
  if (roots.size() != 1) {
    std::ostringstream ss;
    ss << "expected one blood$kern_kern." << shortName << " definition, found";
    for (const auto& r : roots) ss << " " << r;
    fail(ss.str());
  }
  std::string rootName = roots[0];
  Function* srcRoot = Src.getFunction(rootName);
  Abi abi = deriveAbi(*srcRoot, shortName);
  Closure cl = computeClosure(Src, rootName);
  bool rootWasInternal = srcRoot->hasLocalLinkage();

  auto P = CloneModule(Src);
  P->setModuleIdentifier("");
  P->setSourceFileName("blood");
  P->setTargetTriple(Triple(triple));
  P->setDataLayout(datalayout);

  // Keep only closure definitions and reachable external declarations.
  std::vector<Function*> eraseFns;
  for (Function& F : *P) {
    std::string n = F.getName().str();
    bool keep = cl.defs.count(n) || cl.ext.count(n);
    if (!keep) eraseFns.push_back(&F);
  }
  for (Function* F : eraseFns) F->eraseFromParent();
  reorderFunctions(*P, cl.order);

  // Strip module metadata and unused globals/comdats.
  eraseMetadata(*P);
  stripProfAndSite(*P);
  for (Function& F : *P) {
    if (F.isDeclaration()) {
      // The text-stage pipeline carries declarations without their host
      // attribute groups; keep parameter attrs only.
      F.setAttributes(F.getAttributes().removeFnAttributes(P->getContext()));
      continue;
    }
    bool isRoot = F.getName() == rootName;
    stripHostAttrs(F);
    adjustInlining(F, isRoot);
    if (amdgcn) moveAllocasPrivate(F);
    F.clearMetadata();
  }
  // Erase all module globals: the stage module only carries kernel functions
  // and their external declarations. (Site metadata operands were replaced
  // above, and global-to-global constant references disappear with them.)
  std::vector<GlobalVariable*> gvs;
  for (GlobalVariable& GV : P->globals()) gvs.push_back(&GV);
  for (GlobalVariable* GV : gvs) GV->setInitializer(nullptr);
  for (GlobalVariable* GV : gvs) GV->eraseFromParent();
  std::vector<GlobalAlias*> gas;
  for (GlobalAlias& GA : P->aliases()) gas.push_back(&GA);
  for (GlobalAlias* GA : gas) GA->eraseFromParent();
  std::vector<GlobalIFunc*> gis;
  for (GlobalIFunc& GI : P->ifuncs()) gis.push_back(&GI);
  for (GlobalIFunc* GI : gis) GI->eraseFromParent();
  P->getComdatSymbolTable().clear();

  Function* root = P->getFunction(rootName);
  if (!root) fail("root disappeared while cloning: " + rootName);
  if (rootWasInternal) {
    root->setLinkage(GlobalValue::ExternalLinkage);
    root->setDSOLocal(false);
  }
  runPassPipeline(*P);

  // Recompute closure after inlining and drop unused definitions/declarations.
  Closure cl2 = computeClosure(*P, rootName);
  std::vector<Function*> erase2;
  for (Function& F : *P) {
    std::string n = F.getName().str();
    bool keep = cl2.defs.count(n) || cl2.ext.count(n);
    if (!keep) erase2.push_back(&F);
  }
  for (Function* F : erase2) F->eraseFromParent();
  root = P->getFunction(rootName);
  if (!root) fail("root missing after pass pipeline: " + rootName);
  if (rootWasInternal) root->setLinkage(GlobalValue::InternalLinkage);

  // Consume launch_bounds(max_threads, min_blocks).
  unsigned threads = 0;
  bool sawLaunchBounds = false;
  std::vector<Instruction*> eraseInsts;
  for (BasicBlock& BB : *root) {
    for (Instruction& I : BB) {
      auto* CB = dyn_cast<CallBase>(&I);
      if (!CB) continue;
      const Function* callee = CB->getCalledFunction();
      if (!callee) {
        Value* op = CB->getCalledOperand();
        if (op) op = op->stripPointerCasts();
        callee = dyn_cast<Function>(op);
      }
      if (!callee || callee->getName() != "__vein_gpu_launch_bounds") continue;
      sawLaunchBounds = true;
      if (CB->arg_size() != 2) fail("launch_bounds expects two arguments");
      auto* CI = dyn_cast<ConstantInt>(CB->getArgOperand(0));
      if (!CI) fail("launch_bounds arguments must fold to compile-time constants");
      threads = static_cast<unsigned>(CI->getZExtValue());
      eraseInsts.push_back(&I);
    }
  }
  if (!sawLaunchBounds) {
    for (Function& F : *P) {
      if (F.isDeclaration()) continue;
      for (BasicBlock& BB : F) {
        for (Instruction& I : BB) {
          auto* CB = dyn_cast<CallBase>(&I);
          if (!CB) continue;
          const Function* callee = CB->getCalledFunction();
          if (callee && callee->getName() == "__vein_gpu_launch_bounds") {
            fail("launch_bounds directive was not inlined into root");
          }
        }
      }
    }
    fail("kernel " + shortName + " has no launch_bounds(max_threads, min_blocks) directive");
  }
  if (threads == 0 || threads > 1024) {
    fail("kernel " + shortName + " launch_bounds threads out of range 1..1024");
  }
  for (Instruction* I : eraseInsts) {
    if (!I->use_empty()) fail("launch_bounds result is still used");
    I->eraseFromParent();
  }

  Prepared prep;
  prep.M = std::move(P);
  prep.root = rootName;
  prep.abi = abi;
  prep.threads = threads;
  prep.rootWasInternal = rootWasInternal;
  prep.bodyOrder = cl2.order;
  prep.extOrder = cl2.extOrder;
  return prep;
}

const std::vector<std::string>& amdgcnShimOrder() {
  static const std::vector<std::string> order = {
      "__vein_gpu_q6k_tile", "__vein_gpu_q6kf16_tile", "__vein_gpu_q6kf16_tile_h",
      "__vein_gpu_q4k_tile", "__vein_gpu_q4kf16_tile", "__vein_gpu_q4kf16_tile_h",
      "__vein_gpu_q4kf16_pair_swiglu_h", "__vein_gpu_q4kf16_pair_mapped_swiglu_h",
      "__vein_gpu_q4kf16_pair_panel_swiglu_h", "__vein_gpu_q5kf16_pair_swiglu_h",
      "__vein_gpu_q5kf16_pair_mapped_swiglu_h", "__vein_gpu_q5kf16_pair_panel_swiglu_h",
      "__vein_gpu_q5kf16_tile", "__vein_gpu_q5kf16_tile_h",
      "__vein_gpu_q5kf16_moe_tile_h", "__vein_gpu_q5kf16_moe_panel_h",
      "__vein_gpu_q6kf16_moe_tile_h", "__vein_gpu_q6kf16_moe_panel_h",
      "__vein_gpu_q8_tile", "__vein_gpu_q8f16_tile", "__vein_gpu_q8f16_reg_tile",
      "__vein_gpu_q8q8_tile", "__vein_gpu_w8a8_tile"};
  return order;
}

std::string readShim(const std::string& shimsDir, const std::string& name) {
  return readFile(shimsDir + "/" + name);
}

std::vector<std::pair<std::string, std::string>> readIrDefines(const std::string& text) {
  std::istringstream in(text);
  std::vector<std::string> lines;
  std::string line;
  while (std::getline(in, line)) lines.push_back(line);
  std::vector<std::pair<std::string, std::string>> blocks;
  size_t i = 0;
  while (i < lines.size()) {
    if (!startsWith(lines[i], "define internal ")) {
      ++i;
      continue;
    }
    size_t at = lines[i].find('@');
    size_t paren = lines[i].find('(', at == std::string::npos ? 0 : at);
    if (at == std::string::npos || paren == std::string::npos || paren <= at + 1) {
      fail("unrecognized define in AMDGPU IR: " + lines[i]);
    }
    std::string name = lines[i].substr(at + 1, paren - at - 1);
    std::vector<std::string> block{lines[i]};
    ++i;
    while (i < lines.size() && lines[i] != "}") {
      block.push_back(lines[i]);
      ++i;
    }
    if (i >= lines.size()) fail("unterminated AMDGPU definition " + name);
    block.push_back(lines[i]);
    std::ostringstream ss;
    for (size_t k = 0; k < block.size(); ++k) {
      if (k) ss << "\n";
      ss << block[k];
    }
    blocks.emplace_back(name, ss.str());
    ++i;
  }
  return blocks;
}

std::vector<std::string> callSymbolsInText(const std::string& text) {
  std::vector<std::string> out;
  for (size_t i = 0; i + 1 < text.size(); ++i) {
    if (text[i] != '@') continue;
    size_t j = i + 1;
    while (j < text.size()) {
      unsigned char c = static_cast<unsigned char>(text[j]);
      if (std::isalnum(c) || c == '_' || c == '$' || c == '.') {
        ++j;
      } else {
        break;
      }
    }
    if (j > i + 1 && j < text.size() && text[j] == '(') {
      out.push_back(text.substr(i + 1, j - i - 1));
    }
    i = j;
  }
  return out;
}

std::string amdgcnDefsFor(const std::string& shimsDir, unsigned threads, Module& P) {
  std::string baseText = replaceAll(readShim(shimsDir, "_base.ll"), "__THREADS__", std::to_string(threads));
  auto baseBlocks = readIrDefines(baseText);
  std::unordered_map<std::string, std::string> baseByName;
  for (auto& kv : baseBlocks) baseByName[kv.first] = kv.second;
  std::set<std::string> shimSet(amdgcnShimOrder().begin(), amdgcnShimOrder().end());
  std::vector<std::string> pending;
  for (Function& F : P) {
    if (F.isDeclaration()) continue;
    for (const auto& callee : callsInFunction(F)) pending.push_back(callee);
  }
  std::unordered_set<std::string> neededBase;
  std::unordered_map<std::string, std::string> neededShims;
  while (!pending.empty()) {
    std::string sym = pending.back();
    pending.pop_back();
    if (neededBase.count(sym) || neededShims.count(sym)) continue;
    auto it = baseByName.find(sym);
    if (it != baseByName.end()) {
      neededBase.insert(sym);
      for (const auto& c : callSymbolsInText(it->second)) pending.push_back(c);
    } else if (shimSet.count(sym)) {
      std::string block = rstripNewlines(readFile(shimsDir + "/" + sym + ".ll"));
      neededShims[sym] = block;
      for (const auto& c : callSymbolsInText(block)) pending.push_back(c);
    }
  }
  std::vector<std::string> parts;
  parts.push_back(rstripNewlines(readShim(shimsDir, "_globals.ll")));
  for (auto& kv : baseBlocks) {
    if (neededBase.count(kv.first)) parts.push_back(kv.second);
  }
  for (const auto& sym : shimSet) {
    auto it = neededShims.find(sym);
    if (it != neededShims.end()) parts.push_back(it->second);
  }
  parts.push_back(rstripNewlines(readShim(shimsDir, "_decls.ll")));
  std::ostringstream out;
  for (size_t i = 0; i < parts.size(); ++i) {
    if (i) out << "\n\n";
    out << parts[i];
  }
  return out.str();
}

void linkModule(Module& Dest, std::unique_ptr<Module> Src, const std::string& what) {
  std::vector<std::string> internalDefs;
  for (Function& F : *Src) {
    if (!F.isDeclaration() && F.hasLocalLinkage()) {
      internalDefs.push_back(F.getName().str());
      F.setLinkage(GlobalValue::ExternalLinkage);
    }
  }
  if (Linker::linkModules(Dest, std::move(Src))) fail("failed to link " + what);
  for (const auto& name : internalDefs) {
    Function* F = Dest.getFunction(name);
    if (!F) fail("linked definition missing: " + name);
    F->setLinkage(GlobalValue::InternalLinkage);
  }
}

void stripDeclarationAttrs(Module& P) {
  for (Function& F : P) {
    if (F.isDeclaration()) {
      F.setAttributes(F.getAttributes().removeFnAttributes(P.getContext()));
    }
  }
}


void verifyOrFail(Module& M, const std::string& what) {
  bool broken = verifyModule(M, &errs());
  if (broken) fail("invalid IR after " + what);
}

std::string moduleToString(Module& M) {
  std::string s;
  raw_string_ostream OS(s);
  M.print(OS, nullptr);
  OS.flush();
  return s;
}

struct Sections {
  std::vector<std::string> bodies;
  std::vector<std::string> decls;
  std::vector<std::string> traps;
  std::vector<std::string> attrs;
};

std::string nameFromLine(const std::string& line) {
  size_t at = line.find('@');
  if (at == std::string::npos) return "";
  size_t i = at + 1;
  if (i < line.size() && line[i] == '"') {
    size_t j = line.find('"', i + 1);
    if (j == std::string::npos) return "";
    return line.substr(i + 1, j - i - 1);
  }
  size_t j = i;
  while (j < line.size()) {
    unsigned char c = static_cast<unsigned char>(line[j]);
    if (std::isalnum(c) || c == '_' || c == '$' || c == '.') ++j;
    else break;
  }
  return line.substr(i, j - i);
}

std::vector<unsigned> attrIdsIn(const std::string& text) {
  std::set<unsigned> ids;
  for (size_t i = 0; i < text.size(); ++i) {
    if (text[i] != '#') continue;
    size_t j = i + 1;
    if (j >= text.size() || !std::isdigit(static_cast<unsigned char>(text[j]))) continue;
    unsigned v = 0;
    while (j < text.size() && std::isdigit(static_cast<unsigned char>(text[j]))) {
      v = v * 10u + static_cast<unsigned>(text[j] - '0');
      ++j;
    }
    ids.insert(v);
    i = j - 1;
  }
  return std::vector<unsigned>(ids.begin(), ids.end());
}

Sections extractSections(Prepared& prep, const std::set<std::string>& shimDecls) {
  Module& P = *prep.M;
  // Turn reachable trap declarations into definitions before printing sections.
  std::vector<Function*> trapDecls;
  for (Function& F : P) {
    if (F.isDeclaration() && containsAnyTrap(F.getName().str())) trapDecls.push_back(&F);
  }
  Function* trapFn = Intrinsic::getOrInsertDeclaration(&P, Intrinsic::trap);
  std::unordered_set<std::string> trapNames;
  for (Function* D : trapDecls) {
    FunctionType* ft = D->getFunctionType();
    std::string name = D->getName().str();
    Function* NewF = Function::Create(ft, GlobalValue::InternalLinkage, name, &P);
    for (unsigned i = 0; i < D->arg_size(); ++i) {
      NewF->getArg(i)->setName(D->getArg(i)->getName());
    }
    BasicBlock* BB = BasicBlock::Create(P.getContext(), "entry", NewF);
    IRBuilder<> B(BB);
    B.CreateCall(trapFn);
    B.CreateUnreachable();
    D->replaceAllUsesWith(NewF);
    D->eraseFromParent();
    trapNames.insert(name);
  }
  stripDeclarationAttrs(P);
  std::string text = moduleToString(P);

  std::istringstream in(text);
  std::vector<std::string> lines;
  std::string line;
  while (std::getline(in, line)) lines.push_back(line);
  std::unordered_map<std::string, std::string> defs;
  std::unordered_map<std::string, std::string> declLines;
  std::vector<std::string> declOrder;
  std::map<unsigned, std::string> attrs;
  for (size_t i = 0; i < lines.size();) {
    const std::string& l = lines[i];
    if (startsWith(l, "define ")) {
      std::string name = nameFromLine(l);
      std::vector<std::string> block{l};
      ++i;
      while (i < lines.size() && lines[i] != "}") {
        block.push_back(lines[i]);
        ++i;
      }
      if (i >= lines.size()) fail("unterminated definition " + name);
      block.push_back(lines[i]);
      std::ostringstream ss;
      for (size_t k = 0; k < block.size(); ++k) {
        if (k) ss << "\n";
        ss << block[k];
      }
      defs[name] = ss.str();
      ++i;
      continue;
    }
    if (startsWith(l, "declare ")) {
      std::string name = nameFromLine(l);
      declLines[name] = l;
      declOrder.push_back(name);
      ++i;
      continue;
    }
    if (startsWith(l, "attributes #")) {
      size_t j = 12;
      unsigned id = 0;
      while (j < l.size() && std::isdigit(static_cast<unsigned char>(l[j]))) {
        id = id * 10u + static_cast<unsigned>(l[j] - '0');
        ++j;
      }
      attrs[id] = l;
      ++i;
      continue;
    }
    ++i;
  }

  Sections out;
  for (const std::string& name : prep.bodyOrder) {
    if (trapNames.count(name)) continue;
    auto it = defs.find(name);
    if (it == defs.end()) fail("missing prepared definition " + name);
    out.bodies.push_back(it->second);
  }
  for (const std::string& name : prep.extOrder) {
    if (!startsWith(name, "llvm.") || shimDecls.count(name)) continue;
    auto it = declLines.find(name);
    if (it != declLines.end()) out.decls.push_back(it->second);
  }
  for (const auto& name : trapNames) {
    auto it = defs.find(name);
    if (it == defs.end()) fail("missing trap definition " + name);
    out.traps.push_back(it->second);
  }
  std::string joined;
  for (const auto& b : out.bodies) joined += b + "\n";
  for (const auto& b : out.traps) joined += b + "\n";
  std::vector<unsigned> ids = attrIdsIn(joined);
  for (unsigned id : ids) {
    auto it = attrs.find(id);
    if (it == attrs.end()) fail("missing attribute group #" + std::to_string(id));
    out.attrs.push_back(it->second);
  }
  return out;
}

std::string joinSections(const std::vector<std::string>& parts) {
  std::ostringstream out;
  for (size_t i = 0; i < parts.size(); ++i) {
    if (i) out << "\n\n";
    out << parts[i];
  }
  out << "\n";
  return out.str();
}

std::string vulkanEntryText(const std::string& shimsDir, const Prepared& prep) {
  unsigned nb = prep.abi.buffers;
  unsigned ns = static_cast<unsigned>(prep.abi.scalars.size());
  std::ostringstream params;
  const std::string bufTy = "target(\"spirv.VulkanBuffer\", [0 x i32], 12, 1)";
  const std::string getPtr =
      "llvm.spv.resource.getpointer.p11.tspirv.VulkanBuffer_a0i32_12_1t";
  for (unsigned j = 0; j < ns; ++j) {
    params << "  %p" << j << " = call ptr addrspace(11) @" << getPtr << "(" << bufTy
           << " %h, i32 " << j << ")\n";
    params << "  %w" << j << " = load i32, ptr addrspace(11) %p" << j << ", align 4\n";
    if (prep.abi.scalars[j] == "f32") {
      params << "  %v" << j << " = bitcast i32 %w" << j << " to float\n";
    } else {
      params << "  %v" << j << " = add i32 %w" << j << ", 0\n";
    }
  }
  std::ostringstream args;
  for (unsigned k = 0; k < nb; ++k) {
    if (k) args << ", ";
    args << "i64 " << k;
  }
  for (unsigned j = 0; j < ns; ++j) {
    args << ", " << (prep.abi.scalars[j] == "f32" ? "float" : "i32") << " %v" << j;
  }
  std::string entry = rstripNewlines(readShim(shimsDir, "_vulkan_entry.ll"));
  entry = replaceAll(entry, "__NB__", std::to_string(nb));
  if (!params.str().empty()) entry = replaceAll(entry, "__PARAMS__", rstripNewlines(params.str()));
  else entry = replaceAll(entry, "__PARAMS__", "");
  entry = replaceAll(entry, "__ROOT__", prep.root);
  entry = replaceAll(entry, "__CALL_ARGS__", args.str());
  entry = replaceAll(entry, "__THREADS__", std::to_string(prep.threads));
  return entry;
}

void validateFinalText(const std::string& text, const std::string& what) {
  LLVMContext C;
  auto M = parseString(text, C, what);
  if (verifyModule(*M, &errs())) fail("invalid IR after " + what);
}

void vulkanKernel(const std::string& srcPath, const std::string& shortName,
                  const std::string& shimsDir, const std::string& outPath) {
  LLVMContext C;
  auto Src = parseFile(srcPath, C);
  Prepared prep = prepareKernel(*Src, shortName, "spirv1.6-unknown-vulkan1.3-compute",
                                kDataLayout, false);
  std::set<std::string> shimDecls = {
      "llvm.spv.flattened.thread.id.in.group", "llvm.spv.group.id.i32",
      "llvm.spv.group.memory.barrier.with.group.sync",
      "llvm.spv.wave.reduce.sum.i32", "llvm.spv.wave.readlane.i32",
      "llvm.trap", "llvm.fabs.f32", "llvm.sqrt.f64"};
  Sections sec = extractSections(prep, shimDecls);
  unsigned nb = prep.abi.buffers;
  unsigned nbind = nb + 1;
  std::string defs = replaceAll(readShim(shimsDir, "_vulkan_defs_" + std::to_string(nbind) + ".ll"),
                                "__THREADS__", std::to_string(prep.threads));
  defs = rstripNewlines(defs);
  std::vector<std::string> parts;
  parts.push_back("source_filename = \"blood\"");
  parts.push_back(std::string("target datalayout = \"") + kDataLayout + "\"");
  parts.push_back("target triple = \"spirv1.6-unknown-vulkan1.3-compute\"");
  parts.insert(parts.end(), sec.bodies.begin(), sec.bodies.end());
  parts.insert(parts.end(), sec.decls.begin(), sec.decls.end());
  parts.insert(parts.end(), sec.traps.begin(), sec.traps.end());
  parts.push_back(defs);
  parts.insert(parts.end(), sec.attrs.begin(), sec.attrs.end());
  parts.push_back(vulkanEntryText(shimsDir, prep));
  std::string text = joinSections(parts);
  validateFinalText(text, "vulkan kernel assembly");
  writeFile(outPath, text);
}

void amdgcnKernel(const std::string& srcPath, const std::string& shortName,
                  const std::string& datalayout, const std::string& shimsDir,
                  const std::string& outPath) {
  LLVMContext C;
  auto Src = parseFile(srcPath, C);
  Prepared prep = prepareKernel(*Src, shortName, "amdgcn-amd-amdhsa", datalayout, true);
  std::set<std::string> shimDecls = {
      "llvm.amdgcn.workitem.id.x", "llvm.amdgcn.workgroup.id.x",
      "llvm.amdgcn.workgroup.id.y", "llvm.amdgcn.s.barrier",
      "llvm.amdgcn.sched.barrier", "llvm.amdgcn.perm",
      "llvm.amdgcn.permlanx16", "llvm.amdgcn.permlanex16",
      "llvm.fma.v2f16", "llvm.amdgcn.wave.reduce.add.i32",
      "llvm.amdgcn.readlane.i32", "llvm.sqrt.f32", "llvm.exp2.f32",
      "llvm.trap", "llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v16i16",
      "llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16",
      "llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32"};
  Sections sec = extractSections(prep, shimDecls);
  // amdgcn defs selection needs the prepared module functions.
  std::string defs = amdgcnDefsFor(shimsDir, prep.threads, *prep.M);
  defs = rstripNewlines(defs);
  // Build placeholder text directly (template keeps kernel name from shortName).
  unsigned nb = prep.abi.buffers;
  unsigned ns = static_cast<unsigned>(prep.abi.scalars.size());
  std::ostringstream ptrArgs;
  for (unsigned k = 0; k < nb; ++k) {
    if (k) ptrArgs << ", ";
    ptrArgs << "ptr addrspace(1) %a" << k;
  }
  if (nb && ns) ptrArgs << ", ";
  for (unsigned j = 0; j < ns; ++j) {
    if (j) ptrArgs << ", ";
    ptrArgs << (prep.abi.scalars[j] == "f32" ? "float" : "i32") << " %s" << j;
  }
  std::ostringstream toI64;
  for (unsigned k = 0; k < nb; ++k) {
    toI64 << "  %xi" << k << " = ptrtoint ptr addrspace(1) %a" << k << " to i64";
    if (k + 1 < nb) toI64 << "\n";
  }
  std::ostringstream args;
  for (unsigned k = 0; k < nb; ++k) {
    if (k) args << ", ";
    args << "i64 %xi" << k;
  }
  for (unsigned j = 0; j < ns; ++j) {
    args << ", " << (prep.abi.scalars[j] == "f32" ? "float" : "i32") << " %s" << j;
  }
  std::string entryT = rstripNewlines(readShim(shimsDir, "_amdgcn_entry.ll"));
  entryT = replaceAll(entryT, "__KERNEL_NAME__", shortName + "_kernel");
  entryT = replaceAll(entryT, "__PTR_ARGS__", ptrArgs.str());
  entryT = replaceAll(entryT, "__TO_I64__", toI64.str());
  entryT = replaceAll(entryT, "__ROOT__", prep.root);
  entryT = replaceAll(entryT, "__CALL_ARGS__", args.str());
  entryT = replaceAll(entryT, "__THREADS__", std::to_string(prep.threads));
  std::vector<std::string> parts;
  parts.push_back("source_filename = \"blood\"");
  parts.push_back(std::string("target datalayout = \"") + datalayout + "\"");
  parts.push_back("target triple = \"amdgcn-amd-amdhsa\"");
  parts.insert(parts.end(), sec.bodies.begin(), sec.bodies.end());
  parts.insert(parts.end(), sec.decls.begin(), sec.decls.end());
  parts.insert(parts.end(), sec.traps.begin(), sec.traps.end());
  parts.push_back(defs);
  parts.insert(parts.end(), sec.attrs.begin(), sec.attrs.end());
  parts.push_back(entryT);
  std::string text = joinSections(parts);
  validateFinalText(text, "amdgcn kernel assembly");
  writeFile(outPath, text);
}

Function* selectBloodFn(Module& M, const std::string& shortName, std::string& outName) {
  std::string prefix = "blood$kern_kern." + shortName + "$";
  Function* found = nullptr;
  for (Function& F : M) {
    if (!F.isDeclaration() && startsWith(F.getName().str(), prefix)) {
      if (found) fail("multiple Blood functions for " + shortName);
      found = &F;
    }
  }
  if (!found) fail("no Blood function " + shortName + " in input");
  outName = found->getName().str();
  return found;
}

void prepareLegacyModule(Module& P, const std::vector<std::string>& keepNames,
                         bool amdgcn) {
  std::unordered_set<std::string> keep(keepNames.begin(), keepNames.end());
  std::unordered_set<std::string> keepDecls;
  for (Function& F : P) {
    if (!F.isDeclaration() && keep.count(F.getName().str())) {
      for (const auto& callee : callsInFunction(F)) keepDecls.insert(callee);
    }
  }
  std::vector<Function*> removeP;
  for (Function& F : P) {
    if (F.isDeclaration()) {
      if (!keepDecls.count(F.getName().str())) removeP.push_back(&F);
    } else if (!keep.count(F.getName().str())) {
      removeP.push_back(&F);
    }
  }
  for (Function* F : removeP) F->eraseFromParent();
  eraseMetadata(P);
  stripProfAndSite(P);
  for (Function& F : P) {
    if (F.isDeclaration() || !keep.count(F.getName().str())) continue;
    F.setLinkage(GlobalValue::ExternalLinkage);
    F.setVisibility(GlobalValue::HiddenVisibility);
    F.setDSOLocal(false);
    stripHostAttrs(F);
    if (amdgcn) moveAllocasPrivate(F);
    F.clearMetadata();
  }
  std::vector<GlobalVariable*> gvs;
  for (GlobalVariable& GV : P.globals()) gvs.push_back(&GV);
  for (GlobalVariable* GV : gvs) GV->setInitializer(nullptr);
  for (GlobalVariable* GV : gvs) GV->eraseFromParent();
  std::vector<GlobalAlias*> gas;
  for (GlobalAlias& GA : P.aliases()) gas.push_back(&GA);
  for (GlobalAlias* GA : gas) GA->eraseFromParent();
  std::vector<GlobalIFunc*> gis;
  for (GlobalIFunc& GI : P.ifuncs()) gis.push_back(&GI);
  for (GlobalIFunc* GI : gis) GI->eraseFromParent();
  P.getComdatSymbolTable().clear();
}

void vulkanLegacy(const std::string& srcPath, const std::string& shimsDir,
                  const std::string& outPath) {
  LLVMContext& C = *new LLVMContext();
  auto Src = parseFile(srcPath, C);
  std::string sname;
  selectBloodFn(*Src, "k_saxpy", sname);
  auto P = CloneModule(*Src);
  P->setModuleIdentifier("");
  P->setSourceFileName("blood");
  P->setTargetTriple(Triple("spirv1.6-unknown-vulkan1.3-compute"));
  P->setDataLayout(kDataLayout);
  P->getFunctionList().splice(P->getFunctionList().begin(), P->getFunctionList(),
                              P->getFunction(sname));
  prepareLegacyModule(*P, {sname}, false);
  P->setDataLayout("");
  std::string tmpl = rstripNewlines(readShim(shimsDir, "_legacy_vulkan.ll"));
  tmpl = replaceAll(tmpl, "__BODY__", "");
  tmpl = replaceAll(tmpl, "__ATTRS__", "");
  tmpl = replaceAll(tmpl, "__NAME__", sname);
  tmpl += "\ndeclare fastcc float @\"" + sname + "\"(float, float, float)\n";
  linkModule(*P, parseString(tmpl, C, "legacy vulkan template"), "legacy vulkan template");
  stripDeclarationAttrs(*P);
  {
    std::vector<Function*> eraseDecls;
    for (Function& F : *P) {
      if (F.isDeclaration() && !startsWith(F.getName().str(), "llvm.")) {
        eraseDecls.push_back(&F);
      }
    }
    for (Function* F : eraseDecls) F->eraseFromParent();
  }
  P->setDataLayout(kDataLayout);
  verifyOrFail(*P, "legacy vulkan assembly");
  writeFile(outPath, moduleToString(*P));
}

void amdgcnLegacy(const std::string& srcPath, const std::string& datalayout,
                  const std::string& shimsDir, const std::string& outPath) {
  LLVMContext& C = *new LLVMContext();
  auto Src = parseFile(srcPath, C);
  std::string sname, dname;
  selectBloodFn(*Src, "k_saxpy", sname);
  selectBloodFn(*Src, "k_dot", dname);
  auto P = CloneModule(*Src);
  P->setModuleIdentifier("");
  P->setSourceFileName("blood");
  P->setTargetTriple(Triple("amdgcn-amd-amdhsa"));
  P->setDataLayout(datalayout);
  // Legacy output order is saxpy then dot (matching the historical stage).
  P->getFunctionList().splice(P->getFunctionList().begin(), P->getFunctionList(),
                              P->getFunction(dname));
  P->getFunctionList().splice(P->getFunctionList().begin(), P->getFunctionList(),
                              P->getFunction(sname));
  prepareLegacyModule(*P, {sname, dname}, true);
  P->setDataLayout("");
  std::string tmpl = rstripNewlines(readShim(shimsDir, "_legacy_amdgcn.ll"));
  tmpl = replaceAll(tmpl, "__BODIES__", "");
  tmpl = replaceAll(tmpl, "__ATTRS__", "");
  tmpl = replaceAll(tmpl, "__DATALAYOUT__", datalayout);
  tmpl = replaceAll(tmpl, "__SNAME__", sname);
  tmpl = replaceAll(tmpl, "__DNAME__", dname);
  tmpl += "\ndeclare fastcc float @\"" + sname + "\"(float, float, float)\n" +
          "declare fastcc float @\"" + dname + "\"(ptr, i64, ptr, i64)\n";
  linkModule(*P, parseString(tmpl, C, "legacy amdgcn template"), "legacy amdgcn template");
  stripDeclarationAttrs(*P);
  {
    std::vector<Function*> eraseDecls;
    for (Function& F : *P) {
      if (F.isDeclaration() && !startsWith(F.getName().str(), "llvm.")) {
        eraseDecls.push_back(&F);
      }
    }
    for (Function* F : eraseDecls) F->eraseFromParent();
  }
  P->setDataLayout(datalayout);
  verifyOrFail(*P, "legacy amdgcn assembly");
  writeFile(outPath, moduleToString(*P));
}

void emitLaunchers(const std::string& srcPath, const std::string& outPath,
                   const std::vector<std::string>& kernels) {
  LLVMContext C;
  auto Src = parseFile(srcPath, C);
  std::ostringstream out;
  out << "// AUTO-GENERATED by blood_gpu/retarget_llvm.cpp emit-launchers — do not edit by hand.\n"
      << "// Re-generate via: bash blood_gpu/build.sh <OUT_DIR>\n"
      << "namespace phase0\n\n";
  for (size_t idx = 0; idx < kernels.size(); ++idx) {
    const std::string& shortName = kernels[idx];
    Prepared prep = prepareKernel(*Src, shortName, "spirv1.6-unknown-vulkan1.3-compute",
                                  kDataLayout, false);
    unsigned nb = prep.abi.buffers;
    unsigned ns = static_cast<unsigned>(prep.abi.scalars.size());
    unsigned nbind = nb + 1;
    unsigned pbytes = std::max(ns, 1u) * 4u;
    std::ostringstream sig;
    sig << "ctx: VkCtx, spv: str";
    for (unsigned k = 0; k < nb; ++k) sig << ", b" << k << ": VkBuf";
    for (unsigned j = 0; j < ns; ++j) sig << ", s" << j << ": " << prep.abi.scalars[j];
    sig << ", gx: u32, gy: u32, gz: u32";
    std::ostringstream bufs;
    for (unsigned k = 0; k < nb; ++k) bufs << "b" << k << ", ";
    bufs << "pb";
    std::vector<std::string> writes;
    for (unsigned j = 0; j < ns; ++j) {
      std::ostringstream w;
      w << "    pp.write_at(" << j << ", s" << j
        << (prep.abi.scalars[j] == "f32" ? ".to_bits()" : ".to_u32()") << ")";
      writes.push_back(w.str());
    }
    if (writes.empty()) writes.push_back("    pp.write_at(0, 0u32)");
    unsigned tag = 900 + static_cast<unsigned>(idx);
    out << "/// Typed launcher for `" << shortName << "` (threads=" << prep.threads
        << ", buffers=" << nb << ", scalars=[";
    for (unsigned j = 0; j < ns; ++j) {
      if (j) out << ", ";
      out << "'" << prep.abi.scalars[j] << "'";
    }
    out << "]).\n";
    out << "pub fn launch_" << shortName << "(" << sig.str()
        << ") -> u64 needs { std.Unsafe, CRt, VkSys, VkCompute, VkPush, std.sys.Clock, std.sys.Fs } fails { std.Malformed, std.sys.IoError } {\n";
    out << "    let pb = vk_buf(ctx, " << pbytes << "u64, " << tag << ")?\n";
    out << "    let pp = std.ffi.MutPtr<u32>.from_raw(pb.mapped)\n";
    for (const auto& w : writes) out << w << "\n";
    out << "    let pipe = vk_pipe(ctx, spv, " << nbind << "u64, 0u32, 0u64, 0u32)?\n";
    out << "    vk_pipe_bind(ctx, pipe, [" << bufs.str() << "])?\n";
    out << "    let ns = vk_dispatch(ctx, pipe, 0u64, gx, gy, gz)?\n";
    out << "    vk_pipe_free(ctx, pipe)\n";
    out << "    vk_buf_free(ctx, pb)\n";
    out << "    ns\n";
    out << "}\n";
    if (idx + 1 < kernels.size()) out << "\n";
  }
  writeFile(outPath, out.str());
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) fail("missing mode");
  std::string mode = argv[1];
  if (mode == "vulkan-kernel") {
    if (argc != 6) fail("usage: retarget_llvm vulkan-kernel SRC SHORT SHIMS_DIR OUT");
    vulkanKernel(argv[2], argv[3], argv[4], argv[5]);
  } else if (mode == "amdgcn-kernel") {
    if (argc != 7) fail("usage: retarget_llvm amdgcn-kernel SRC SHORT DATALAYOUT SHIMS_DIR OUT");
    amdgcnKernel(argv[2], argv[3], argv[4], argv[5], argv[6]);
  } else if (mode == "emit-launchers") {
    if (argc < 4) fail("usage: retarget_llvm emit-launchers SRC OUT KERNELS...");
    std::vector<std::string> kernels;
    for (int i = 4; i < argc; ++i) kernels.emplace_back(argv[i]);
    emitLaunchers(argv[2], argv[3], kernels);
  } else if (mode == "vulkan") {
    if (argc != 5) fail("usage: retarget_llvm vulkan SRC SHIMS_DIR OUT");
    vulkanLegacy(argv[2], argv[3], argv[4]);
  } else if (mode == "amdgcn") {
    if (argc != 6) fail("usage: retarget_llvm amdgcn SRC DATALAYOUT SHIMS_DIR OUT");
    amdgcnLegacy(argv[2], argv[3], argv[4], argv[5]);
  } else {
    fail("unknown mode " + mode);
  }
  return 0;
}
