// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "ceed.hpp"

#include <algorithm>
#include <string_view>
#include <ceed/backend.h>
#include "basis.hpp"
#include "utils/omp.hpp"

namespace palace::ceed
{

namespace internal
{

static std::vector<Ceed> ceeds, pc_ceeds;
static bool use_pc_ceeds = false, use_pc_fallback = false;

const std::vector<Ceed> &GetCeedObjects()
{
  return use_pc_ceeds ? pc_ceeds : ceeds;
}

std::size_t NumCeeds()
{
  return GetCeedObjects().size();
}

bool UsePreconditionerFallback()
{
  return use_pc_fallback;
}

std::vector<Ceed> GetAllCeedObjects()
{
  std::vector<Ceed> all(ceeds);
  all.insert(all.end(), pc_ceeds.begin(), pc_ceeds.end());
  return all;
}

const std::vector<Ceed> &GetCeedObjectSet(Ceed ceed)
{
  // CeedGetParent returns a new reference: only the address is needed here.
  Ceed parent;
  PalaceCeedCall(ceed, CeedGetParent(ceed, &parent));
  const Ceed root = parent;
  PalaceCeedCall(ceed, CeedDestroy(&parent));
  if (std::find(pc_ceeds.begin(), pc_ceeds.end(), root) != pc_ceeds.end())
  {
    return pc_ceeds;
  }
  return ceeds;
}

}  // namespace internal

namespace
{

void InitializeCeeds(const char *resource, const char *jit_source_dir,
                     std::vector<Ceed> &ceeds)
{
  PalacePragmaOmp(parallel)
  {
    PalacePragmaOmp(master)
    {
      // Only parallelize libCEED operators over threads when not using the GPU.
      const int nt =
          std::string_view(resource).starts_with("/cpu") ? utils::GetNumActiveThreads() : 1;
      ceeds.resize(nt, nullptr);
    }
  }

  // Master thread initializes all Ceed objects (ineherently sequential anyway due to shared
  // resources).
  for (std::size_t i = 0; i < ceeds.size(); i++)
  {
    int ierr = CeedInit(resource, &ceeds[i]);
    MFEM_VERIFY(!ierr, "Failed to initialize libCEED with resource " << resource << "!");
    Ceed ceed = ceeds[i];

    // Configure error handling (allow errors to be handled by PalaceCeedCallBackend or
    // PalaceCeedCall).
    PalaceCeedCall(ceed, CeedSetErrorHandler(ceed, CeedErrorStore));

    // Configure QFunction search path.
    if (jit_source_dir)
    {
      PalaceCeedCall(ceed, CeedAddJitSourceRoot(ceed, jit_source_dir));
    }
  }
}

void FinalizeCeeds(std::vector<Ceed> &ceeds)
{
  for (std::size_t i = 0; i < ceeds.size(); i++)
  {
    int ierr = CeedDestroy(&ceeds[i]);
    MFEM_VERIFY(!ierr, "Failed to finalize libCEED!");
  }
  ceeds.clear();
}

std::string PrintResource(const std::vector<Ceed> &ceeds)
{
  MFEM_VERIFY(!ceeds.empty(),
              "libCEED must be initialized before querying the active backend!");
  Ceed ceed = ceeds[0];
  const char *ceed_resource;
  PalaceCeedCall(ceed, CeedGetResource(ceed, &ceed_resource));
  return std::string(ceed_resource);
}

}  // namespace

void Initialize(const char *resource, const char *jit_source_dir, const char *pc_resource)
{
  InitializeCeeds(resource, jit_source_dir, internal::ceeds);
  if (pc_resource && *pc_resource)
  {
    InitializeCeeds(pc_resource, jit_source_dir, internal::pc_ceeds);
  }
}

void Finalize()
{
  // Cached bases own references to their creating Ceed contexts and must be released before
  // dropping Palace's top-level context references.
  internal::FinalizeBasisCache();

  // Destroy Ceed context(s).
  FinalizeCeeds(internal::ceeds);
  FinalizeCeeds(internal::pc_ceeds);
  internal::use_pc_ceeds = false;
}

std::string Print()
{
  return PrintResource(internal::ceeds);
}

std::string PrintPreconditioner()
{
  return HasPreconditionerBackend() ? PrintResource(internal::pc_ceeds) : Print();
}

bool HasPreconditionerBackend()
{
  return !internal::pc_ceeds.empty();
}

PreconditionerBackendScope::PreconditionerBackendScope() : prev(internal::use_pc_ceeds)
{
  MFEM_ASSERT(!utils::InParallel(),
              "PreconditionerBackendScope cannot change the libCEED backend within an "
              "OpenMP parallel region!");
  internal::use_pc_ceeds = HasPreconditionerBackend();
}

PreconditionerBackendScope::~PreconditionerBackendScope()
{
  internal::use_pc_ceeds = prev;
}

bool PreconditionerFallbackIsPrimary()
{
  if (!HasPreconditionerBackend() || internal::pc_ceeds.size() != internal::ceeds.size())
  {
    return false;
  }
  Ceed ceed = internal::pc_ceeds[0], fallback = nullptr;
  PalaceCeedCall(ceed, CeedGetOperatorFallbackCeed(ceed, &fallback));
  if (!fallback)
  {
    return false;
  }
  const char *resource;
  PalaceCeedCall(ceed, CeedGetResource(fallback, &resource));
  const bool same = (PrintResource(internal::ceeds) == resource);
  PalaceCeedCall(ceed, CeedDestroy(&fallback));
  return same;
}

PreconditionerFallbackScope::PreconditionerFallbackScope() : prev(internal::use_pc_fallback)
{
  MFEM_ASSERT(!utils::InParallel(),
              "PreconditionerFallbackScope cannot be used within an OpenMP parallel region!");
  internal::use_pc_fallback = true;
}

PreconditionerFallbackScope::~PreconditionerFallbackScope()
{
  internal::use_pc_fallback = prev;
}

CeedMemType GetUsableMemType(Ceed ceed)
{
  CeedMemType mem;
  PalaceCeedCall(ceed, CeedGetPreferredMemType(ceed, &mem));
  if (!mfem::Device::Allows(mfem::Backend::DEVICE_MASK) && mem == CEED_MEM_DEVICE)
  {
    mem = CEED_MEM_HOST;
  }
  return mem;
}

void InitConstantLineBasis(Ceed ceed, CeedInt num_comp, CeedInt num_qpts, CeedBasis *basis)
{
  // Note: ceed::GetCeedTopology(CEED_TOPOLOGY_LINE) == 1.
  mfem::Vector Bt(num_qpts), Gt(num_qpts), qX(num_qpts), qW(num_qpts);
  Bt = 1.0;
  Gt = 0.0;
  qX = 0.0;
  qW = 0.0;
  PalaceCeedCall(ceed, CeedBasisCreateH1(ceed, CEED_TOPOLOGY_LINE, num_comp, 1, num_qpts,
                                         Bt.GetData(), Gt.GetData(), qX.GetData(),
                                         qW.GetData(), basis));
}

void InitCeedVector(const mfem::Vector &v, Ceed ceed, CeedVector *cv, bool init,
                    bool take_array)
{
  const CeedMemType mem = GetUsableMemType(ceed);
  const auto *data = v.Read(mem == CEED_MEM_DEVICE);
  if (init)
  {
    PalaceCeedCall(ceed, CeedVectorCreate(ceed, v.Size(), cv));
  }
  else
  {
    CeedSize length;
    PalaceCeedCall(ceed, CeedVectorGetLength(*cv, &length));
    MFEM_VERIFY(length == static_cast<CeedSize>(v.Size()),
                "Cannot re-point a libCEED vector at an MFEM vector with a different "
                "length ("
                    << length << " != " << v.Size() << ")!");
    if (take_array)
    {
      PalaceCeedCall(ceed, CeedVectorTakeArray(*cv, mem, nullptr));
    }
  }
  PalaceCeedCall(
      ceed, CeedVectorSetArray(*cv, mem, CEED_USE_POINTER, const_cast<CeedScalar *>(data)));
}

CeedElemTopology GetCeedTopology(mfem::Geometry::Type geom)
{
  switch (geom)
  {
    case mfem::Geometry::SEGMENT:
      return CEED_TOPOLOGY_LINE;
    case mfem::Geometry::TRIANGLE:
      return CEED_TOPOLOGY_TRIANGLE;
    case mfem::Geometry::SQUARE:
      return CEED_TOPOLOGY_QUAD;
    case mfem::Geometry::TETRAHEDRON:
      return CEED_TOPOLOGY_TET;
    case mfem::Geometry::CUBE:
      return CEED_TOPOLOGY_HEX;
    case mfem::Geometry::PRISM:
      return CEED_TOPOLOGY_PRISM;
    case mfem::Geometry::PYRAMID:
      return CEED_TOPOLOGY_PYRAMID;
    default:
      MFEM_ABORT("This type of element is not supported!");
      return CEED_TOPOLOGY_LINE;  // Silence compiler warning
  }
}

mfem::Geometry::Type GetMfemTopology(CeedElemTopology geom)
{
  switch (geom)
  {
    case CEED_TOPOLOGY_LINE:
      return mfem::Geometry::SEGMENT;
    case CEED_TOPOLOGY_TRIANGLE:
      return mfem::Geometry::TRIANGLE;
    case CEED_TOPOLOGY_QUAD:
      return mfem::Geometry::SQUARE;
    case CEED_TOPOLOGY_TET:
      return mfem::Geometry::TETRAHEDRON;
    case CEED_TOPOLOGY_HEX:
      return mfem::Geometry::CUBE;
    case CEED_TOPOLOGY_PRISM:
      return mfem::Geometry::PRISM;
    case CEED_TOPOLOGY_PYRAMID:
      return mfem::Geometry::PYRAMID;
    default:
      MFEM_ABORT("This type of element is not supported!");
      return mfem::Geometry::SEGMENT;  // Silence compiler warning
  }
}

CeedAssemblyScratch::CeedAssemblyScratch(Ceed ceed_) : ceed(ceed_) {}

CeedAssemblyScratch::~CeedAssemblyScratch()
{
  for (auto &v : vectors)
  {
    PalaceCeedCall(ceed, CeedVectorDestroy(&v));
  }
  for (auto &r : restrictions)
  {
    PalaceCeedCall(ceed, CeedElemRestrictionDestroy(&r));
  }
  for (auto &b : bases)
  {
    PalaceCeedCall(ceed, CeedBasisDestroy(&b));
  }
}

}  // namespace palace::ceed
